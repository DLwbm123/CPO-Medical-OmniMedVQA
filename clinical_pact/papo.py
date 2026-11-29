"""GSPO with the preregistered two-branch perception and entropy objective."""
from hashlib import blake2b

import torch
from torch.utils.checkpoint import checkpoint
from trl.trainer.utils import selective_log_softmax

from .blind_anchor import binary_item
from .v3_memory import candidate_tokens, fp32_scores


def patch_mask(n, ratio, seed, step, item_id):
    key = blake2b(f'{seed}:{step}:{item_id}'.encode(),digest_size=8).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(key,'big'))
    return torch.rand(n,generator=generator)<ratio


def masked_patches(pixels, grids, image_processor, cfg, seed, step, item_id):
    side = cfg['patch']
    if image_processor.patch_size != side or grids.ndim!=2 or not torch.equal(grids,grids[:1].expand_as(grids)):
        raise ValueError('PAPO expects identical 14-pixel image grids across one rollout group')
    patches = int(grids[0].prod())
    width = pixels.size(1)
    if pixels.shape[0] != patches*len(grids) or width != 3*image_processor.temporal_patch_size*side**2:
        raise ValueError('unexpected normalized patch tensor shape')
    mask = patch_mask(patches,cfg['mask_ratio'],seed,step,item_id).to(pixels.device)
    means=pixels.new_tensor(image_processor.image_mean)
    std=pixels.new_tensor(image_processor.image_std)
    black = (-means/std).repeat_interleave(width//3)
    return torch.where(mask.repeat(len(grids)).reshape(-1,1),black,pixels)


def masked_mean(values, mask):
    valid = mask.bool()
    return (values.masked_fill(~valid,0.).sum(-1)/valid.sum(-1).clamp_min(1)).mean()


def papo_terms(real, masked, real_entropy, masked_entropy, mask):
    # Skip padding before the exponential, including its backward.
    delta = (real.float()-masked.float()).masked_fill(~mask.bool(),0.)
    kl = delta.expm1()-delta
    return (masked_mean(kl,mask), masked_mean(real_entropy,mask), masked_mean(masked_entropy,mask))


def token_entropy(row):
    logp = row.float().log_softmax(dim=-1)
    return -(logp.exp()*logp).sum(dim=-1)


class PAPOMixin:
    def __init__(self, *args, papo_config, **kwargs):
        super().__init__(*args, **kwargs)
        self.papo_cfg = papo_config
        self.papo_enabled = any(papo_config[k] for k in ('gamma','eta1','eta2'))
        self._papo_loss = False
        self._papo_terms = []
        self._papo_predictions = []
        self.papo_rows = {str(r['id']):r for r in self.train_dataset.rows}
        self.papo_tokens = candidate_tokens(self.pact_processor.tokenizer,'pathvqa')

    def _generate_and_score_completions(self,inputs):
        self._papo_id = str(inputs[0]['pact_question_id'])
        return super()._generate_and_score_completions(inputs)

    def _papo_pixels(self,values,grids):
        return masked_patches(values,grids,self.pact_processor.image_processor,self.papo_cfg,
                              self.args.seed,self.state.global_step,self._papo_id)

    def _get_per_token_logps_and_entropies(self,model,input_ids,attention_mask,logits_to_keep,
                                         batch_size=None,compute_entropy=False,pixel_values=None,
                                         image_grid_thw=None,num_images=None,**kwargs):
        if not self._papo_loss:
            return super()._get_per_token_logps_and_entropies(
                model,input_ids,attention_mask,logits_to_keep,batch_size=batch_size,
                compute_entropy=compute_entropy,pixel_values=pixel_values,image_grid_thw=image_grid_thw,
                num_images=num_images,**kwargs)
        if num_images!=[1]*len(input_ids) or pixel_values is None:
            raise ValueError('PAPO requires one aligned image per completion')
        answers = input_ids[:,-logits_to_keep:]
        model_args=dict(input_ids=input_ids,attention_mask=attention_mask,image_grid_thw=image_grid_thw,
                        logits_to_keep=logits_to_keep+1,use_cache=False)

        def branch(pixels):
            logits=model(**model_args,pixel_values=pixels).logits[:,:-1]/self.temperature
            logps=checkpoint(selective_log_softmax,logits,answers,use_reentrant=False)
            # A single row at a time avoids retaining the FP32 full vocabulary
            # probabilities for every response position and both image views.
            entropies=torch.stack([checkpoint(token_entropy,row,use_reentrant=False) for row in logits])
            return logps,entropies

        real,real_h = branch(pixel_values)
        masked,mask_h = branch(self._papo_pixels(pixel_values,image_grid_thw))
        self._papo_current=papo_terms(real,masked,real_h,mask_h,self._papo_valid)
        return real, real_h.detach() if compute_entropy else None

    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        if not self.papo_enabled:
            return super().compute_loss(model,inputs,return_outputs,num_items_in_batch)
        self._papo_valid=inputs['completion_mask']
        self._papo_current=None
        self._papo_loss=True
        try:
            loss=super().compute_loss(model,inputs,return_outputs,num_items_in_batch)
        finally:
            self._papo_loss=False
        if self._papo_current is None:
            raise RuntimeError('the GSPO loss path did not provide PAPO token distributions')
        kl,real_h,mask_h=self._papo_current
        self._papo_current=None
        self._papo_terms.append(tuple(float(x.detach()) for x in (kl,real_h,mask_h)))
        row=self.papo_rows[self._papo_id]
        if binary_item(row):
            with torch.no_grad():
                cfg=(model,self.pact_processor,row,self.accelerator.device,self.papo_tokens)
                a=fp32_scores(*cfg)
                b=fp32_scores(*cfg,pixel_transform=self._papo_pixels)
                self._papo_predictions.append((int(a.argmax())==0,int(b.argmax())==0))
        cfg=self.papo_cfg
        penalty=-cfg['gamma']*kl+cfg['eta1']*real_h+cfg['eta2']*mask_h
        return loss+penalty/self.args.gradient_accumulation_steps

    def papo_stats(self):
        values=self._papo_terms
        if not values:
            return None
        result={k:sum(x[i] for x in values)/len(values) for i,k in
                enumerate(('perception_kl','real_entropy','masked_entropy'))}
        n=len(self._papo_predictions)
        result.update(closed_questions=n,
            real_yes_fraction=sum(x[0] for x in self._papo_predictions)/n if n else None,
            masked_yes_fraction=sum(x[1] for x in self._papo_predictions)/n if n else None)
        values.clear()
        self._papo_predictions.clear()
        return result
