# -*- coding: utf-8 -*-
"""
RadAI Model — MedGaze Transformer
===================================
NOTE: This file is a Google Colab notebook exported to Python.
It is designed to run on Google Colab with a GPU and Google Drive mounted.
All file paths reference /content/drive/MyDrive/ which is the standard
Colab + Google Drive path. It will not run locally without modification.

To run: open the original Colab notebook at
    https://colab.research.google.com/drive/1PvPvMz9SscGBlwBHoF-jsrWOD4dJJBKc

This file is included in the repo for reference and reproducibility only.
The video pipeline (pipeline/) does not depend on this file.
"""

from google.colab import drive #importing drive
drive.mount('/content/drive', force_remount=True)

from google.colab import drive
drive.mount('/content/drive')

import numpy as np
import os
import random
import torch
import argparse
from os.path import join



torch.autograd.set_detect_anomaly(True)
def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cpu.manual_seed(seed)
    torch.cpu.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def fixations2seq(fixations,  max_len):
    processed_fixs = []
    for fix in fixations:
        processed_fixs.append({'tgt_seq_y': torch.tensor(np.array(fix['Y'])[:max_len]), 'tgt_seq_x': torch.tensor(np.array(fix['X'])[:max_len]), 'tgt_seq_t': torch.tensor(np.array(fix['T'])[:max_len]),
        'task': fix['task'], 'img_name':fix['name']})
    return processed_fixs



args={
    'head_lr':1e-6,
    'tail_lr':1e-4,
    'belly_lr':2e-6,
    'dataset_dir': "",  # dataset path
    'train_file':'train_egd_ref_128_dur.json',
    'valid_file':'/content/drive/MyDrive/EGD-CXR-TEST-FILE-128X128.json',
    'img_ftrs_dir': "/content/drive/MyDrive/image_features_text_qformer_llm_exp_128_full_eg_reflacx", #image features directory
    'im_h':8,
    'im_w':8,
    'patch_size':16,
    'seed':42,
    'batch_size':32,
    'epochs':500,
    'max_len':50,
    'num_encoder':6,
    'num_decoder':6,
    'hidden_dim':1408,
    'nhead':8,
    'img_hidden_dim':2048,
    'lm_hidden_dim':768,
    'encoder_dropout':0.1,
    'decoder_dropout':0.2,
    'cls_dropout':0.4,
    'retraining':False,

    'model_root':'/content/drive/MyDrive/medgaze_egd_trained_6E_6D_32_1408d.pkg',  #model directory
    'cuda':0,
    'num_workers':6

   }

from torch import nn, Tensor
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torch
from os.path import join
import numpy as np


class fixation_dataset(Dataset):
    def __init__(self, fixs, img_ftrs_dir):
        self.fixs = fixs
        self.img_ftrs_dir = img_ftrs_dir


    def __len__(self):
        return len(self.fixs)

    def __getitem__(self, idx):
        fixation = self.fixs[idx]

        image_ftrs = torch.load(join(self.img_ftrs_dir, fixation['img_name'].replace('jpg', 'pth'))).unsqueeze(0)


        return {'task': fixation['task'], 'tgt_y': fixation['tgt_seq_y'].float(), 'tgt_x': fixation['tgt_seq_x'].float(), 'tgt_t': fixation['tgt_seq_t'].float(),'src_img': image_ftrs,'imid':fixation['img_name'][:-4] }
class COCOSearch18Collator(object):
    def __init__(self, embedding_dict, max_len, im_h, im_w, patch_size):
        self.embedding_dict = embedding_dict
        self.max_len = max_len
        self.im_h = im_h
        self.im_w = im_w
        self.patch_size = patch_size
        self.PAD = [-3, -3, -3]

    def __call__(self, batch):
        batch_tgt_y = []
        batch_tgt_x = []
        batch_tgt_t = []
        batch_imgs = []
        batch_tasks = []
        batch_ids=[]

        for t in batch:
            #print(t.keys())
            batch_tgt_y.append(t['tgt_y'])
            batch_tgt_x.append(t['tgt_x'])
            batch_tgt_t.append(t['tgt_t'])
            batch_imgs.append(t['src_img'])
            batch_tasks.append(self.embedding_dict[t['imid']])
            batch_ids.append(t['imid'])

        batch_tgt_y.append(torch.zeros(self.max_len))
        batch_tgt_x.append(torch.zeros(self.max_len))
        batch_tgt_t.append(torch.zeros(self.max_len))
        batch_tgt_y = pad_sequence(batch_tgt_y, padding_value=self.PAD[0])[:, :-1].unsqueeze(-1)
        batch_tgt_x = pad_sequence(batch_tgt_x, padding_value=self.PAD[1])[:, :-1].unsqueeze(-1)
        batch_tgt_t = pad_sequence(batch_tgt_t, padding_value=self.PAD[2])[:, :-1].unsqueeze(-1)

        batch_imgs = torch.cat(batch_imgs, dim = 0)
        batch_tgt = torch.cat([batch_tgt_y, batch_tgt_x, batch_tgt_t], dim = -1).long().permute(1, 0, 2)
        batch_firstfix = torch.tensor([(self.im_h//2)*self.patch_size, (self.im_w//2)*self.patch_size]).unsqueeze(0).repeat(batch_imgs.size(0), 1)
        batch_tgt_padding_mask = batch_tgt[:, :, 0] == self.PAD[0]


        return batch_imgs, batch_tgt, batch_tgt_padding_mask, batch_tasks, batch_firstfix,batch_ids

PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain_opt2.7b": "configs/models/blip2/blip2_pretrain_opt2.7b.yaml",
        "pretrain_opt6.7b": "configs/models/blip2/blip2_pretrain_opt6.7b.yaml",
        "caption_coco_opt2.7b": "configs/models/blip2/blip2_caption_opt2.7b.yaml",
        "caption_coco_opt6.7b": "configs/models/blip2/blip2_caption_opt6.7b.yaml",
    }

# In[6]:

x=np.load(open('/content/drive/MyDrive/embeddings_text_egd_ref.npy', mode='rb'), allow_pickle = True)

# In[7]:

uy=[]

import json

path='/content/drive/MyDrive/full_egd_ref_128_dur.json'


def js_r(filename: str):
    with open(filename) as f_in:
        return json.load(f_in)

fulld=js_r(path)

new_dict = {item['name']:item for item in fulld}
#tasks=[]
for i in x.item().items():
           print(i[0])

           x.item()[i[0]]=new_dict[i[0]+'.jpg']['task']

import torch
import torch.nn.functional as F
from torch import nn, Tensor



class medgaze(nn.Module):
    def __init__(self, transformer, spatial_dim, dropout=0.4, max_len = 7, patch_size  = 16, device = "cuda"):
        super(medgaze, self).__init__()
        self.spatial_dim = spatial_dim
        self.transformer = transformer.to(device)
        self.hidden_dim = transformer.d_model
        #fixation embeddings
        self.querypos_embed = nn.Embedding(max_len,self.hidden_dim).to(device)
        #2D patch positional encoding
        self.patchpos_embed = PositionEmbeddingSine2d(spatial_dim, hidden_dim=1408, normalize=True, device = device)
        #2D pixel positional encoding for initial fixation
        self.queryfix_embed = PositionEmbeddingSine2d((spatial_dim[0] * patch_size, spatial_dim[1] * patch_size), hidden_dim=self.hidden_dim, normalize=True, flatten = False, device = device).pos.to(device)
        #classify fixation, or PAD tokens
        self.token_predictor = nn.Linear(self.hidden_dim, 2).to(device)
        #Gaussian parameters for x,y,t
        self.generator_y_mu = nn.Linear(self.hidden_dim, 1).to(device)
        self.generator_x_mu = nn.Linear(self.hidden_dim, 1).to(device)
        self.generator_t_mu = nn.Linear(self.hidden_dim, 1).to(device)
        self.generator_y_logvar = nn.Linear(self.hidden_dim, 1).to(device)
        self.generator_x_logvar = nn.Linear(self.hidden_dim, 1).to(device)
        self.generator_t_logvar = nn.Linear(self.hidden_dim, 1).to(device)

        self.device = device
        self.max_len = max_len

        self.activation = F.relu
        self.dropout = nn.Dropout(dropout)

        self.softmax = nn.LogSoftmax(dim=-1).to(device)
        #projection for first fixation encoding
        self.firstfix_linear = nn.Linear(self.hidden_dim, self.hidden_dim)

    #reparameterization trick
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def forward(self, src: Tensor, tgt: Tensor, task: Tensor):
        src = src.to(self.device)
        tgt_input = torch.zeros(self.max_len, src.size(0), self.hidden_dim).to(self.device)#Notice that this where we convert target input to zeros

        tgt_input[0, :, :] = self.firstfix_linear(self.queryfix_embed[tgt[:, 0], tgt[:,1], :])
        outs= self.transformer(src=src, tgt=tgt_input, tgt_mask= None, tgt_key_padding_mask = None,
        task = task, querypos_embed = self.querypos_embed.weight.unsqueeze(1), patchpos_embed = self.patchpos_embed)

        outs = self.dropout(outs)
        #print('dhfbhsbdfjjbfjejfjenjfnewjnfjnejwnfjjwe')
        #print(outs.shape)
        #get Gaussian parameters for (x,y,t)
        y_mu, y_logvar, x_mu, x_logvar, t_mu, t_logvar = self.generator_y_mu(outs),self.generator_y_logvar(outs), self.generator_x_mu(outs), self.generator_x_logvar(outs), self.generator_t_mu(outs), self.generator_t_logvar(outs)

        return self.softmax(self.token_predictor(outs)), self.activation(self.reparameterize(y_mu, y_logvar)),self.activation(self.reparameterize(x_mu, x_logvar)), self.activation(self.reparameterize(t_mu, t_logvar))

import math
import torch
from torch import nn

class PositionEmbeddingSine1d(nn.Module):
    def __init__(self, max_len, hidden_dim=768, temperature=1000, normalize=False, scale=None, device = "cuda"):
        super(PositionEmbeddingSine1d, self).__init__()
        normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.device = device
        position = torch.arange(max_len).unsqueeze(1)
        if normalize:
            eps = 1e-6
            position = position / (max_len - 1 + eps) * scale
        div_term = torch.exp(torch.arange(0, hidden_dim, 2) * (-math.log(temperature) / hidden_dim))
        self.pos = torch.zeros(max_len, hidden_dim)
        self.pos[:, 0::2] = torch.sin(position * div_term)
        self.pos[:, 1::2] = torch.cos(position * div_term)
        self.pos = self.pos.unsqueeze(1).to(device)

    def forward(self, x):
        return x + self.pos[:x.size(0), :].to(self.device)

class PositionEmbeddingSine2d(nn.Module):
    def __init__(self, spatial_dim, hidden_dim=768, temperature=10000, normalize=False, scale=None, flatten = True, device = "cuda"):
        super(PositionEmbeddingSine2d, self).__init__()
        self.num_pos_feats = hidden_dim // 2
        normalize = normalize
        self.h, self.w = spatial_dim
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.device = device
        position_y = torch.arange(self.h).unsqueeze(1)
        position_x = torch.arange(self.w).unsqueeze(1)
        if normalize:
            eps = 1e-6
            position_y = position_y / (self.h - 1 + eps) * scale
            position_x = position_x / (self.w - 1 + eps) * scale
        div_term = torch.exp(torch.arange(0, self.num_pos_feats, 2).float() * (-math.log(temperature) / self.num_pos_feats))
        pe_y = torch.zeros(self.h, 1, self.num_pos_feats)
        pe_x = torch.zeros(1, self.w, self.num_pos_feats)
        pe_y[:, 0, 0::2] = torch.sin(position_y * div_term)
        pe_y[:, 0, 1::2] = torch.cos(position_y * div_term)
        pe_x[0, :, 0::2] = torch.sin(position_x * div_term)
        pe_x[0, :, 1::2] = torch.cos(position_x * div_term)
        pe_y = pe_y.repeat(1, self.w, 1)
        pe_x = pe_x.repeat(self.h, 1, 1)
        self.pos = torch.cat((pe_y, pe_x), dim=-1).permute(2, 0, 1)
        if flatten:
            self.pos =  self.pos.view(hidden_dim, -1).permute(1,0).unsqueeze(1)
        else:
            self.pos = self.pos.permute(1,2,0)
        del pe_y, pe_x, position_y, position_x

    def forward(self, x):
        return x.to(self.device) + self.pos.to(self.device)


class FixationEmbeddingLearned2d(nn.Module):
    """
    Absolute pos embedding, learned.
    """
    def __init__(self, spatial_dim, hidden_dim = 768, device = "cpu"):
        super(FixationEmbeddingLearned2d, self).__init__()
        self.h, self.w = spatial_dim
        self.row_embed = nn.Embedding(self.h, hidden_dim//2)
        self.col_embed = nn.Embedding(self.w, hidden_dim//2)
        self.device = device
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.row_embed.weight)
        nn.init.uniform_(self.col_embed.weight)

    def forward(self, token):
        x_emb = self.col_embed(token[:, :, 1])
        y_emb = self.row_embed(token[:, :, 0])
        pos = torch.cat([y_emb, x_emb], dim = -1).to(self.device)
        return pos

"""

```
# This is formatted as code
```

# Transformers
"""

!pip install salesforce-lavis --no-deps -q

!pip install iopath -q

from torchvision.models.detection import maskrcnn_resnet50_fpn
import torchvision.transforms as T
import copy
from typing import Optional
#from lavis.common import dist_utils

import torch
import torch.nn.functional as F
from torch import nn, Tensor

#ResNet-50 backbone
class ResNetCOCO(nn.Module):
    def __init__(self, device = "cuda"):
        super(ResNetCOCO, self).__init__()
        self.resnet = maskrcnn_resnet50_fpn(pretrained=True).backbone.body.to(device)
        self.device = device

    def forward(self, x: torch.Tensor)-> torch.Tensor:
        x = x.to(self.device)
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)

        bs, ch, _, _ = x.size()
        x = x.view(bs, ch, -1).permute(0, 2, 1)

        return x


class Transformer(nn.Module):

    def __init__(self, d_model=512, img_hidden_dim = 2048, lm_dmodel = 768, nhead=8, num_encoder_layers=2,
                 num_decoder_layers=6, dim_feedforward=512, encoder_dropout=0.1, decoder_dropout = 0.2,
                 activation="relu", normalize_before=False,
                 return_intermediate_dec=False, device = "cuda"):
        super().__init__()
        self.device = device


        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                encoder_dropout, activation, normalize_before).to(device)
        encoder_norm = nn.LayerNorm(d_model)
        #encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm).to(device)
        input_proj = nn.Linear(img_hidden_dim, d_model).to(device)
        encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm).to(device)

        self.encoder =  TransformerEncoderWrapper(encoder, input_proj, encoder_dropout, device).to(device)

        #self.encoder =  TransformerEncoderWrapper(device).to(device)


        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                decoder_dropout, activation, normalize_before).to(device)
        decoder_norm = nn.LayerNorm(d_model)
        decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec).to(device)

        dropout = nn.Dropout(decoder_dropout)
        self.decoder = TransformerDecoderWrapper(d_model, activation, decoder, dropout, device)



        self.d_model = d_model
        self.lm_dmodel = lm_dmodel
        self.nhead = nhead


    def forward(self, src: Tensor, tgt: Tensor, task:Tensor, src_mask: Optional[Tensor] = None, tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None, src_key_padding_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None, memory_key_padding_mask: Optional[Tensor] = None,
                querypos_embed: Optional[Tensor] = None, patchpos_embed: Optional[Tensor] = None):

        enoutput= self.encoder(src,  task)

        output = self.decoder(tgt, enoutput,  tgt_mask=tgt_mask, memory_mask=memory_mask,
                              tgt_key_padding_mask=tgt_key_padding_mask,
                              memory_key_padding_mask=memory_key_padding_mask,
                              querypos_embed = querypos_embed, patchpos_embed = patchpos_embed)

        return output

#from lavis.common.dist_utils import download_cached_file, is_dist_avail_and_initialized
class TransformerEncoderWrapper(nn.Module):

    def __init__(self, encoder, input_proj, dropout, device):
        super().__init__()
        self.device = device
        self.lip=Blip2OPT()
        self.device = device
        self.encoder = encoder.to(device)
        self.input_proj = input_proj.to(device)

        self.dropout = nn.Dropout(dropout)
        self._reset_parameters(self.encoder)
        self._reset_parameters(self.input_proj)


    def _reset_parameters(self, mod):
        for p in mod.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, task,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                patchpos_embed: Optional[Tensor] = None):
                src_proj = self.input_proj(src).permute(1,0,2)#input projection from 2048 -> d

                output = self.encoder(src_proj, mask=mask, src_key_padding_mask=src_key_padding_mask, patchpos_embed=patchpos_embed)#transformer encoder
                #url_or_filename='https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained.pth'
                #cached_file = download_cached_file(
                #url_or_filename, check_hash=True, progress=True
            #)
                #checkpoint = torch.load(cached_file, map_location=torch.device('cuda:3'))


                #state_dict=checkpoint['model']
                #self.lip.load_state_dict(state_dict, strict=False)
                outputs=self.lip(output,task)

                return outputs


class TransformerDecoderWrapper(nn.Module):
    def __init__(self, d_model, activation, decoder, dropout, device):
        super().__init__()
        self.device = device
        self.activation = _get_activation_fn(activation)
        self.decoder = decoder.to(device)
        self.dropout = dropout
        self.projd=nn.Linear(64,640)
        self.linear = nn.Linear(2560, d_model)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else pos(tensor)

    def forward(self,tgt,  memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                querypos_embed: Optional[Tensor] = None,
                patchpos_embed: Optional[Tensor] = None):
        #vision-semantic joint embedding
        #print(memory.shape)
        memory_task = self.dropout(self.activation(self.linear(memory)))
        #mem=self.projd(memory.permute(0,2,1))
        memory_task=memory_task.permute(1,0,2)

        #decoder
        #print('memory_task')
        #print(memory_task.shape)
        #print('dbfjdf')
        output = self.decoder(tgt, memory_task, tgt_mask=tgt_mask, memory_mask=memory_mask,
                              tgt_key_padding_mask=tgt_key_padding_mask,
                              memory_key_padding_mask=memory_key_padding_mask,
                              querypos_embed = querypos_embed, patchpos_embed = patchpos_embed)
        return output

class TransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                querypos_embed: Optional[Tensor] = None,
                patchpos_embed: Optional[Tensor] = None):
        output = tgt

        intermediate = []

        for idx, layer in enumerate(self.layers):
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           querypos_embed = querypos_embed,
                           patchpos_embed = patchpos_embed)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output





class TransformerDecoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else pos + tensor

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                querypos_embed: Optional[Tensor] = None,
                patchpos_embed: Optional[Tensor] = None):

        q = k = v = self.with_pos_embed(tgt, querypos_embed)
        tgt2 = self.self_attn(q, k, value=v, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, querypos_embed),
                                   key=patchpos_embed(memory),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                querypos_embed: Optional[Tensor] = None,
                patchpos_embed: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = v = self.with_pos_embed(tgt2, querypos_embed)
        tgt2 = self.self_attn(q, k, value=v, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, querypos_embed),
                                   key=patchpos_embed(memory),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                querypos_embed: Optional[Tensor] = None,
                patchpos_embed: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask,
                           querypos_embed = querypos_embed,
                           patchpos_embed = patchpos_embed)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask,
                           querypos_embed = querypos_embed,
                           patchpos_embed = patchpos_embed)

class TransformerEncoder(nn.Module):

    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                patchpos_embed: Optional[Tensor] = None):
        output = src

        for layer in self.layers:
            output = layer(output, pos=patchpos_embed, src_mask = mask, src_key_padding_mask = src_key_padding_mask)

        if self.norm is not None:
            output = self.norm(output)

        return output
class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else pos(tensor)

    def forward_post(self,
                     src,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     patchpos_embed: Optional[Tensor] = None):
        q = k = self.with_pos_embed(src, patchpos_embed)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)



def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")

"""# LLM"""

!pip install decord -q

"""
 Copyright (c) 2023, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""
import logging
from packaging import version

import torch
from torch.cuda.amp import autocast as autocast
import torch.nn as nn

from lavis.common.registry import registry
from lavis.models.blip2_models.blip2 import Blip2Base, disabled_train
#from lavis.models.blip2_models.modeling_opt import OPTForCausalLM, OPTConfig
from transformers import AutoTokenizer, OPTConfig
import transformers



class Blip2OPT(Blip2Base):
    """
    BLIP2 OPT model.
    Supported model types:
        - pretrained_opt2.7b: pretrained model with OPT2.7b
        - pretrained_opt6.7b: pretrained model with OPT6.7b
        - caption_coco_opt2.7b: fintuned image captioning model with OPT2.7b
        - caption_coco_opt6.7b: fintuned image captioning model with OPT6.7b
    Usage:
        >>> from lavis.models import load_model
        >>> model = load_model("blip2_opt", "caption_coco_opt2.7b")
    """

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain_opt2.7b": "configs/models/blip2/blip2_pretrain_opt2.7b.yaml",
        "pretrain_opt6.7b": "configs/models/blip2/blip2_pretrain_opt6.7b.yaml",
        "caption_coco_opt2.7b": "configs/models/blip2/blip2_caption_opt2.7b.yaml",
        "caption_coco_opt6.7b": "configs/models/blip2/blip2_caption_opt6.7b.yaml",
    }

    def __init__(
        self,
        vit_model="eva_clip_g",
        img_size=364,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        num_query_token=32,
        opt_model="facebook/opt-2.7b",
        prompt="",
        max_txt_len=32,
        apply_lemmatizer=False,
    ):
        """
        apply_lemmatizer: when set to True, postprocess predict_answers() result with lemmas.
        """
        super().__init__()
        transformers_version = version.parse(transformers.__version__)
        assert transformers_version >= version.parse("4.27"), "BLIP-2 OPT requires transformers>=4.27"

        self.tokenizer = self.init_tokenizer()



        self.Qformer, self.query_tokens = self.init_Qformer(
            num_query_token, 1408
        )
        self.Qformer.cls = None
        self.Qformer.bert.embeddings.word_embeddings = None
        self.Qformer.bert.embeddings.position_embeddings = None
        for layer in self.Qformer.bert.encoder.layer:
            layer.output = None
            layer.intermediate = None

        self.opt_tokenizer = AutoTokenizer.from_pretrained(opt_model, use_fast=False)
        self.opt_model = OPTForCausalLM.from_pretrained(
            opt_model, torch_dtype=torch.float16
        )
        for name, param in self.opt_model.named_parameters():
            param.requires_grad = False
        self.eos_token_id = self.opt_tokenizer(
            "\n", add_special_tokens=False
        ).input_ids[0]

        self.opt_proj = nn.Linear(
            self.Qformer.config.hidden_size, self.opt_model.config.hidden_size
        )

        self.max_txt_len = max_txt_len
        self.prompt = prompt
        prompt_tokens = self.opt_tokenizer(self.prompt, return_tensors="pt")
        self.prompt_length = prompt_tokens.attention_mask.sum(1)

        self._apply_lemmatizer = apply_lemmatizer
        self._lemmatizer = None

    def forward(self, img,task):
        image =img.permute(1,0,2)
        text = task[0:len(image)]


        image_embeds = image

        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        #print("image dimension _embedidng qformer ")
        #print(image_embeds.shape)

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            use_cache=True,
            return_dict=True,
        )

        inputs_opt = self.opt_proj(query_output.last_hidden_state)
        atts_opt = torch.ones(inputs_opt.size()[:-1], dtype=torch.long).to(image.device)

        self.opt_tokenizer.padding_side = "right"

        text = [t + "\n" for t in task]
        #print(text)
        opt_tokens = self.opt_tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
        ).to(image.device)

        #print("some_sus")
        #print(inputs_opt.shape)


        inputs_embeds = self.opt_model.model.decoder.embed_tokens(opt_tokens.input_ids)
        #print(inputs_embeds.shape)
        inputs_embeds = torch.cat([inputs_opt, inputs_embeds], dim=1)
        #print(inputs_embeds.shape)
        attention_mask = torch.cat([atts_opt, opt_tokens.attention_mask], dim=1)

        with self.maybe_autocast():
            outputs = self.opt_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True

            )


        return outputs.logits

    @torch.no_grad()
    def generate(
        self,
        samples,
        use_nucleus_sampling=False,
        num_beams=5,
        max_length=30,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.0,
        length_penalty=1.0,
        num_captions=1,
        temperature=1,
    ):
        """
        Args:
            samples (dict): A dictionary containing the following keys:
                - image (torch.Tensor): A tensor of shape (batch_size, 3, H, W)
            use_nucleus_sampling (bool): Whether to use nucleus sampling. If False, use top-k sampling.
            num_beams (int): Number of beams for beam search. 1 means no beam search.
            max_length (int): The maximum length of the sequence to be generated.
            min_length (int): The minimum length of the sequence to be generated.
            top_p (float): The cumulative probability for nucleus sampling.
            repetition_penalty (float): The parameter for repetition penalty. 1.0 means no penalty.
            num_captions (int): Number of captions to be generated for each image.
        Returns:
            captions (list): A list of strings of length batch_size * num_captions.
        """
        image = samples["image"]
        with self.maybe_autocast():
            image_embeds = self.ln_vision(self.visual_encoder(image))
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
                image.device
            )

            query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )

            inputs_opt = self.opt_proj(query_output.last_hidden_state)
            atts_opt = torch.ones(inputs_opt.size()[:-1], dtype=torch.long).to(
                image.device
            )

            if "prompt" in samples.keys():
                prompt = samples["prompt"]
            else:
                prompt = self.prompt

            prompt = [prompt] * image.size(0)

            opt_tokens = self.opt_tokenizer(
                prompt,
                return_tensors="pt",
                padding="max_len",
                truncation=True,
                max_length=self.max_txt_len,
            ).to(image.device)
            attention_mask = torch.cat([atts_opt, opt_tokens.attention_mask], dim=1)

            # new version for transformers>=4.27
            inputs_embeds = self.opt_model.get_input_embeddings()(opt_tokens.input_ids)
            inputs_embeds = torch.cat([inputs_opt,inputs_embeds],dim=1)

            outputs = self.opt_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                do_sample=use_nucleus_sampling,
                top_p=top_p,
                temperature=temperature,
                num_beams=num_beams,
                max_length=max_length,
                min_length=min_length,
                eos_token_id=self.eos_token_id,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                num_return_sequences=num_captions,
            )
            output_text = self.opt_tokenizer.batch_decode(
                outputs, skip_special_tokens=True
            )

            # previous version for transformers<4.27
            # if use_nucleus_sampling:
            #     query_embeds = inputs_opt.repeat_interleave(num_captions, dim=0)
            #     num_beams = 1
            # else:
            #     query_embeds = inputs_opt.repeat_interleave(num_beams, dim=0)

            # outputs = self.opt_model.generate(
            #     input_ids=input_ids,
            #     query_embeds=query_embeds,
            #     attention_mask=attention_mask,
            #     do_sample=use_nucleus_sampling,
            #     top_p=top_p,
            #     temperature=temperature,
            #     num_beams=num_beams,
            #     max_new_tokens=max_length,
            #     min_length=min_length,
            #     eos_token_id=self.eos_token_id,
            #     repetition_penalty=repetition_penalty,
            #     length_penalty=length_penalty,
            #     num_return_sequences=num_captions,
            # )

            # prompt_length = opt_tokens.input_ids.shape[1]
            # output_text = self.opt_tokenizer.batch_decode(
            #     outputs[:, prompt_length:], skip_special_tokens=True
            # )

            output_text = [text.strip() for text in output_text]
            return output_text


    def predict_answers(
        self,
        samples,
        num_beams=5,
        inference_method="generate",
        max_len=10,
        min_len=1,
        num_ans_candidates=128,
        answer_list=None,
        prompt="",
        length_penalty=0,
        **kwargs
    ):
        image = samples["image"]
        with self.maybe_autocast():
            image_embeds = self.ln_vision(self.visual_encoder(image))
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
                image.device
            )

            query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )

            inputs_opt = self.opt_proj(query_output.last_hidden_state)
            atts_opt = torch.ones(inputs_opt.size()[:-1], dtype=torch.long).to(
                image.device
            )

            if isinstance(samples["text_input"], str):
                samples["text_input"] = [samples["text_input"]]
            if prompt:
                text_input = [prompt.format(question) for question in samples["text_input"]]
            else:
                text_input = samples["text_input"]

            self.opt_tokenizer.padding_side = "left"
            opt_tokens = self.opt_tokenizer(
                text_input,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
            ).to(image.device)

            attention_mask = torch.cat([atts_opt, opt_tokens.attention_mask], dim=1)

            # require transformers>=4.27
            inputs_embeds = self.opt_model.get_input_embeddings()(opt_tokens.input_ids)
            inputs_embeds = torch.cat([inputs_opt,inputs_embeds],dim=1)

            outputs = self.opt_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                do_sample=False,
                num_beams=num_beams,
                max_new_tokens=max_len,
                min_length=min_len,
                eos_token_id=self.eos_token_id,
                length_penalty=length_penalty,
            )
            output_text = self.opt_tokenizer.batch_decode(
                outputs, skip_special_tokens=True
            )
            output_text = [text.strip() for text in output_text]
        if self._apply_lemmatizer or ("apply_lemmatizer" in samples.keys() and samples["apply_lemmatizer"]):
            output_text = self._lemmatize(output_text)

        return output_text

    def _lemmatize(self, answers):
        def apply(answer):
            doc = self.lemmatizer(answer)

            words = []
            for token in doc:
                if token.pos_ in ["NOUN", "VERB"]:
                    words.append(token.lemma_)
                else:
                    words.append(token.text)
            answer = " ".join(words)

            return answer

        return [apply(answer) for answer in answers]

    @property
    def lemmatizer(self):
        if self._lemmatizer is None:
            try:
                import spacy

                self._lemmatizer = spacy.load("en_core_web_sm")
            except ImportError:
                logging.error(
                    """
                    Please install spacy and en_core_web_sm model to apply lemmatization.
                    python -m spacy download en_core_web_sm
                    OR
                    import spacy.cli
                    spacy.cli.download("en_core_web_sm")
                    """
                )
                exit(1)

        return self._lemmatizer

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size")
        num_query_token = cfg.get("num_query_token")
        opt_model = cfg.get("opt_model")

        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)

        prompt = cfg.get("prompt", "")
        max_txt_len = cfg.get("max_txt_len", 32)

        apply_lemmatizer = cfg.get("apply_lemmatizer", False)

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            num_query_token=num_query_token,
            opt_model=opt_model,
            prompt=prompt,
            max_txt_len=max_txt_len,
            apply_lemmatizer=apply_lemmatizer,
        )
        model.load_checkpoint_from_config(cfg)

        return model

!pip install webdataset fairscale decord ftfy -q

!apt-get install -y python3.10 python3.10-distutils
!update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1
!curl -sS https://bootstrap.pypa.io/get-pip.py | python3.10
!python3.10 -m pip install salesforce-lavis

"""# OPT LLM"""

# coding=utf-8
# Copyright 2022 The Fairseq Authors and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" PyTorch OPT model."""
import random
from typing import List, Optional, Tuple, Union

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from transformers.activations import ACT2FN
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import (
    add_code_sample_docstrings,
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    logging,
    replace_return_docstrings,
)
from transformers.models.opt.configuration_opt import OPTConfig


logger = logging.get_logger(__name__)

_CHECKPOINT_FOR_DOC = "facebook/opt-350m"
_CONFIG_FOR_DOC = "OPTConfig"
_TOKENIZER_FOR_DOC = "GPT2Tokenizer"

# Base model docstring
_EXPECTED_OUTPUT_SHAPE = [1, 8, 1024]

# SequenceClassification docstring
_CHECKPOINT_FOR_SEQUENCE_CLASSIFICATION = "ArthurZ/opt-350m-dummy-sc"
_SEQ_CLASS_EXPECTED_LOSS = 1.71
_SEQ_CLASS_EXPECTED_OUTPUT = "'LABEL_0'"

# QuestionAnswering docstring
_QA_EXPECTED_OUTPUT = "'a nice puppet'"
_QA_EXPECTED_LOSS = 7.41
_QA_TARGET_START_INDEX = 14
_QA_TARGET_END_INDEX = 15

OPT_PRETRAINED_MODEL_ARCHIVE_LIST = [
    "facebook/opt-125m",
    "facebook/opt-350m",
    "facebook/opt-1.3b",
    "facebook/opt-2.7b",
    "facebook/opt-6.7b",
    "facebook/opt-13b",
    "facebook/opt-30b",
    # See all OPT models at https://huggingface.co/models?filter=opt
]


def _make_causal_mask(
    input_ids_shape: torch.Size, dtype: torch.dtype, past_key_values_length: int = 0
):
    """
    Make causal mask used for bi-directional self-attention.
    """
    bsz, tgt_len = input_ids_shape
    mask = torch.full((tgt_len, tgt_len), torch.tensor(torch.finfo(dtype).min))
    mask_cond = torch.arange(mask.size(-1))
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)

    if past_key_values_length > 0:
        mask = torch.cat(
            [torch.zeros(tgt_len, past_key_values_length, dtype=dtype), mask], dim=-1
        )
    return mask[None, None, :, :].expand(
        bsz, 1, tgt_len, tgt_len + past_key_values_length
    )


def _expand_mask(mask: torch.Tensor, dtype: torch.dtype, tgt_len: Optional[int] = None):
    """
    Expands attention_mask from `[bsz, seq_len]` to `[bsz, 1, tgt_seq_len, src_seq_len]`.
    """
    bsz, src_len = mask.size()
    tgt_len = tgt_len if tgt_len is not None else src_len

    expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)

    inverted_mask = 1.0 - expanded_mask

    return inverted_mask.masked_fill(
        inverted_mask.to(torch.bool), torch.finfo(dtype).min
    )


class OPTLearnedPositionalEmbedding(nn.Embedding):
    """
    This module learns positional embeddings up to a fixed maximum size.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        # OPT is set up so that if padding_idx is specified then offset the embedding ids by 2
        # and adjust num_embeddings appropriately. Other models don't have this hack
        self.offset = 2
        super().__init__(num_embeddings + self.offset, embedding_dim)

    def forward(
        self, attention_mask: torch.LongTensor, past_key_values_length: int = 0
    ):
        """`input_ids_shape` is expected to be [bsz x seqlen]."""
        attention_mask = attention_mask.long()

        # create positions depending on attention_mask
        positions = (
            torch.cumsum(attention_mask, dim=1).type_as(attention_mask) * attention_mask
        ).long() - 1

        # cut positions if `past_key_values_length` is > 0
        positions = positions[:, past_key_values_length:]

        return super().forward(positions + self.offset)


class OPTAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        is_decoder: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads

        if (self.head_dim * num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {num_heads})."
            )
        self.scaling = self.head_dim**-0.5
        self.is_decoder = is_decoder

        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return (
            tensor.view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_value_states: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        layer_head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        """Input shape: Batch x Time x Channel"""

        # if key_value_states are provided this layer is used as a cross-attention layer
        # for the decoder
        is_cross_attention = key_value_states is not None

        bsz, tgt_len, _ = hidden_states.size()

        # get query proj
        query_states = self.q_proj(hidden_states) * self.scaling
        # get key, value proj
        if is_cross_attention and past_key_value is not None:
            # reuse k,v, cross_attentions
            key_states = past_key_value[0]
            value_states = past_key_value[1]
        elif is_cross_attention:
            # cross_attentions
            key_states = self._shape(self.k_proj(key_value_states), -1, bsz)
            value_states = self._shape(self.v_proj(key_value_states), -1, bsz)
        elif past_key_value is not None:
            # reuse k, v, self_attention
            key_states = self._shape(self.k_proj(hidden_states), -1, bsz)
            value_states = self._shape(self.v_proj(hidden_states), -1, bsz)
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        else:
            # self_attention
            key_states = self._shape(self.k_proj(hidden_states), -1, bsz)
            value_states = self._shape(self.v_proj(hidden_states), -1, bsz)

        if self.is_decoder:
            # if cross_attention save Tuple(torch.Tensor, torch.Tensor) of all cross attention key/value_states.
            # Further calls to cross_attention layer can then reuse all cross-attention
            # key/value_states (first "if" case)
            # if uni-directional self-attention (decoder) save Tuple(torch.Tensor, torch.Tensor) of
            # all previous decoder key/value_states. Further calls to uni-directional self-attention
            # can concat previous decoder key/value_states to current projected key/value_states (third "elif" case)
            # if encoder bi-directional self-attention `past_key_value` is always `None`
            past_key_value = (key_states, value_states)

        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)
        key_states = key_states.view(*proj_shape)
        value_states = value_states.view(*proj_shape)

        src_len = key_states.size(1)
        attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))

        if attn_weights.size() != (bsz * self.num_heads, tgt_len, src_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz * self.num_heads, tgt_len, src_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, tgt_len, src_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, tgt_len, src_len)}, but is {attention_mask.size()}"
                )
            attn_weights = (
                attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
                + attention_mask
            )
            attn_weights = torch.max(
                attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min)
            )
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

        # upcast to fp32 if the weights are in fp16. Please see https://github.com/huggingface/transformers/pull/17437
        if attn_weights.dtype == torch.float16:
            attn_weights = nn.functional.softmax(
                attn_weights, dim=-1, dtype=torch.float32
            ).to(torch.float16)
        else:
            attn_weights = nn.functional.softmax(attn_weights, dim=-1)

        if layer_head_mask is not None:
            if layer_head_mask.size() != (self.num_heads,):
                raise ValueError(
                    f"Head mask for a single layer should be of size {(self.num_heads,)}, but is"
                    f" {layer_head_mask.size()}"
                )
            attn_weights = layer_head_mask.view(1, -1, 1, 1) * attn_weights.view(
                bsz, self.num_heads, tgt_len, src_len
            )
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

        if output_attentions:
            # this operation is a bit awkward, but it's required to
            # make sure that attn_weights keeps its gradient.
            # In order to do so, attn_weights have to be reshaped
            # twice and have to be reused in the following
            attn_weights_reshaped = attn_weights.view(
                bsz, self.num_heads, tgt_len, src_len
            )
            attn_weights = attn_weights_reshaped.view(
                bsz * self.num_heads, tgt_len, src_len
            )
        else:
            attn_weights_reshaped = None

        attn_probs = nn.functional.dropout(
            attn_weights, p=self.dropout, training=self.training
        )

        attn_output = torch.bmm(attn_probs, value_states)

        if attn_output.size() != (bsz * self.num_heads, tgt_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, tgt_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.view(bsz, self.num_heads, tgt_len, self.head_dim)
        attn_output = attn_output.transpose(1, 2)

        # Use the `embed_dim` from the config (stored in the class) rather than `hidden_state` because `attn_output` can be
        # partitioned aross GPUs when using tensor-parallelism.
        attn_output = attn_output.reshape(bsz, tgt_len, self.embed_dim)

        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights_reshaped, past_key_value


class OPTDecoderLayer(nn.Module):
    def __init__(self, config: OPTConfig):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.self_attn = OPTAttention(
            embed_dim=self.embed_dim,
            num_heads=config.num_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
        )
        self.do_layer_norm_before = config.do_layer_norm_before
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]

        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.fc1 = nn.Linear(self.embed_dim, config.ffn_dim)
        self.fc2 = nn.Linear(config.ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        layer_head_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
    ) -> Tuple[
        torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]
    ]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            layer_head_mask (`torch.FloatTensor`, *optional*): mask for attention heads in a given layer of size
                `(encoder_attention_heads,)`.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """

        residual = hidden_states

        # 125m, 1.7B, ..., 175B applies layer norm BEFORE attention
        if self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            past_key_value=past_key_value,
            attention_mask=attention_mask,
            layer_head_mask=layer_head_mask,
            output_attentions=output_attentions,
        )
        hidden_states = nn.functional.dropout(
            hidden_states, p=self.dropout, training=self.training
        )
        hidden_states = residual + hidden_states

        # 350m applies layer norm AFTER attention
        if not self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)

        # Fully Connected
        hidden_states_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_states.size(-1))
        residual = hidden_states

        # 125m, 1.7B, ..., 175B applies layer norm BEFORE attention
        if self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)

        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)

        hidden_states = self.fc2(hidden_states)
        hidden_states = nn.functional.dropout(
            hidden_states, p=self.dropout, training=self.training
        )

        hidden_states = (residual + hidden_states).view(hidden_states_shape)

        # 350m applies layer norm AFTER attention
        if not self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


OPT_START_DOCSTRING = r"""
    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`OPTConfig`]):
            Model configuration class with all the parameters of the model. Initializing with a config file does not
            load the weights associated with the model, only the configuration. Check out the
            [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""


@add_start_docstrings(
    "The bare OPT Model outputting raw hidden-states without any specific head on top.",
    OPT_START_DOCSTRING,
)
class OPTPreTrainedModel(PreTrainedModel):

    config_class = OPTConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["OPTDecoderLayer"]
    _keys_to_ignore_on_load_unexpected = [r"decoder\.version"]

    def _init_weights(self, module):
        std = self.config.init_std
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def _set_gradient_checkpointing(self, module, value=False):
        if isinstance(module, (OPTDecoder)):
            module.gradient_checkpointing = value


OPT_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
            it.

            Indices can be obtained using [`GPT2Tokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            [What are input IDs?](../glossary#input-ids)
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)

            Indices can be obtained using [`OPTTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            If `past_key_values` is used, optionally only the last `decoder_input_ids` have to be input (see
            `past_key_values`).

            If you want to change padding behavior, you should read [`modeling_opt._prepare_decoder_attention_mask`]
            and modify to your needs. See diagram 1 in [the paper](https://arxiv.org/abs/1910.13461) for more
            information on the default strategy.
        head_mask (`torch.Tensor` of shape `(encoder_layers, encoder_attention_heads)`, *optional*):
            Mask to nullify selected heads of the attention modules in the encoder. Mask values selected in `[0, 1]`:

            - 1 indicates the head is **not masked**,
            - 0 indicates the head is **masked**.

        past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
            `(batch_size, num_heads, sequence_length, embed_size_per_head)`) and 2 additional tensors of shape
            `(batch_size, num_heads, encoder_sequence_length, embed_size_per_head)`.

            Contains pre-computed hidden-states (key and values in the self-attention blocks and in the cross-attention
            blocks) that can be used (see `past_key_values` input) to speed up sequential decoding.

            If `past_key_values` are used, the user can optionally input only the last `decoder_input_ids` (those that
            don't have their past key value states given to this model) of shape `(batch_size, 1)` instead of all
            `decoder_input_ids` of shape `(batch_size, sequence_length)`.
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation. This
            is useful if you want more control over how to convert `input_ids` indices into associated vectors than the
            model's internal embedding lookup matrix.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding (see
            `past_key_values`).
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under returned
            tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors for
            more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
"""


class OPTDecoder(OPTPreTrainedModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`OPTDecoderLayer`]

    Args:
        config: OPTConfig
    """

    def __init__(self, config: OPTConfig):
        super().__init__(config)
        self.dropout = config.dropout
        self.layerdrop = config.layerdrop
        self.padding_idx = config.pad_token_id
        self.max_target_positions = config.max_position_embeddings
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.word_embed_proj_dim, self.padding_idx
        )
        self.embed_positions = OPTLearnedPositionalEmbedding(
            config.max_position_embeddings, config.hidden_size
        )

        if config.word_embed_proj_dim != config.hidden_size:
            self.project_out = nn.Linear(
                config.hidden_size, config.word_embed_proj_dim, bias=False
            )
        else:
            self.project_out = None

        if config.word_embed_proj_dim != config.hidden_size:
            self.project_in = nn.Linear(
                config.word_embed_proj_dim, config.hidden_size, bias=False
            )
        else:
            self.project_in = None

        # Note that the only purpose of `config._remove_final_layer_norm` is to keep backward compatibility
        # with checkpoints that have been fine-tuned before transformers v4.20.1
        # see https://github.com/facebookresearch/metaseq/pull/164
        if config.do_layer_norm_before and not config._remove_final_layer_norm:
            self.final_layer_norm = nn.LayerNorm(config.hidden_size)
        else:
            self.final_layer_norm = None

        self.layers = nn.ModuleList(
            [OPTDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    # Copied from transformers.models.bart.modeling_bart.BartDecoder._prepare_decoder_attention_mask
    def _prepare_decoder_attention_mask(
        self, attention_mask, input_shape, inputs_embeds, past_key_values_length
    ):
        # create causal mask
        # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
        combined_attention_mask = None
        if input_shape[-1] > 1:
            combined_attention_mask = _make_causal_mask(
                input_shape,
                inputs_embeds.dtype,
                past_key_values_length=past_key_values_length,
            ).to(inputs_embeds.device)

        if attention_mask is not None:
            # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
            expanded_attn_mask = _expand_mask(
                attention_mask, inputs_embeds.dtype, tgt_len=input_shape[-1]
            ).to(inputs_embeds.device)
            combined_attention_mask = (
                expanded_attn_mask
                if combined_attention_mask is None
                else expanded_attn_mask + combined_attention_mask
            )

        return combined_attention_mask

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        query_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        r"""
        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you
                provide it.

                Indices can be obtained using [`OPTTokenizer`]. See [`PreTrainedTokenizer.encode`] and
                [`PreTrainedTokenizer.__call__`] for details.

                [What are input IDs?](../glossary#input-ids)
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

                - 1 for tokens that are **not masked**,
                - 0 for tokens that are **masked**.

                [What are attention masks?](../glossary#attention-mask)
            head_mask (`torch.Tensor` of shape `(num_hidden_layers, num_attention_heads)`, *optional*):
                Mask to nullify selected heads of the attention modules. Mask values selected in `[0, 1]`:

                - 1 indicates the head is **not masked**,
                - 0 indicates the head is **masked**.

            past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
                Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of
                shape `(batch_size, num_heads, sequence_length, embed_size_per_head)`) and 2 additional tensors of

                Contains pre-computed hidden-states (key and values in the self-attention blocks and in the
                cross-attention blocks) that can be used (see `past_key_values` input) to speed up sequential decoding.

                If `past_key_values` are used, the user can optionally input only the last `decoder_input_ids` (those
                that don't have their past key value states given to this model) of shape `(batch_size, 1)` instead of
                all `decoder_input_ids` of shape `(batch_size, sequence_length)`.

            inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
                Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation.
                This is useful if you want more control over how to convert `input_ids` indices into associated vectors
                than the model's internal embedding lookup matrix.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            output_hidden_states (`bool`, *optional*):
                Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors
                for more detail.
            return_dict (`bool`, *optional*):
                Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
        """
        print("printing input embeddingskfksf")
        #print(inputs_embeds.shape)
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError(
                "You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time"
            )
        elif input_ids is not None:
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError(
                "You have to specify either decoder_input_ids or decoder_inputs_embeds"
            )

        past_key_values_length = (
            past_key_values[0][0].shape[2] if past_key_values is not None else 0
        )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if query_embeds is not None:
            inputs_embeds = torch.cat([query_embeds, inputs_embeds], dim=1)
            input_shape = inputs_embeds.size()[:-1]

        # embed positions
        if attention_mask is None:
            attention_mask = torch.ones(
                inputs_embeds.shape[:2], dtype=torch.bool, device=inputs_embeds.device
            )
        pos_embeds = self.embed_positions(attention_mask, past_key_values_length)

        attention_mask = self._prepare_decoder_attention_mask(
            attention_mask, input_shape, inputs_embeds, past_key_values_length
        )

        if self.project_in is not None:
            inputs_embeds = self.project_in(inputs_embeds)
        #print("sabfnabfnabsnfbnasbnfbansnfansbf")
        #print(inputs_embeds.shape)
        hidden_states = inputs_embeds + pos_embeds

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        # check if head_mask has a correct number of layers specified if desired
        for attn_mask, mask_name in zip([head_mask], ["head_mask"]):
            if attn_mask is not None:
                if attn_mask.size()[0] != (len(self.layers)):
                    raise ValueError(
                        f"The `{mask_name}` should be specified for {len(self.layers)} layers, but it is for"
                        f" {head_mask.size()[0]}."
                    )

        for idx, decoder_layer in enumerate(self.layers):
            # add LayerDrop (see https://arxiv.org/abs/1909.11556 for description)
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            dropout_probability = random.uniform(0, 1)
            if self.training and (dropout_probability < self.layerdrop):
                continue

            past_key_value = (
                past_key_values[idx] if past_key_values is not None else None
            )

            if self.gradient_checkpointing and self.training:

                if use_cache:
                    logger.warning(
                        "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                    )
                    use_cache = False

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        # None for past_key_value
                        return module(*inputs, output_attentions, None)

                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(decoder_layer),
                    hidden_states,
                    attention_mask,
                    head_mask[idx] if head_mask is not None else None,
                    None,
                )
            else:

                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        if self.final_layer_norm is not None:
            hidden_states = self.final_layer_norm(hidden_states)

        if self.project_out is not None:
            hidden_states = self.project_out(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None
        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, next_cache, all_hidden_states, all_self_attns]
                if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


@add_start_docstrings(
    "The bare OPT Model outputting raw hidden-states without any specific head on top.",
    OPT_START_DOCSTRING,
)
class OPTModel(OPTPreTrainedModel):
    def __init__(self, config: OPTConfig):
        super().__init__(config)
        self.decoder = OPTDecoder(config)
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.decoder.embed_tokens

    def set_input_embeddings(self, value):
        self.decoder.embed_tokens = value

    def get_decoder(self):
        return self.decoder

    @add_start_docstrings_to_model_forward(OPT_INPUTS_DOCSTRING)
    @add_code_sample_docstrings(
        processor_class=_TOKENIZER_FOR_DOC,
        checkpoint=_CHECKPOINT_FOR_DOC,
        output_type=BaseModelOutputWithPast,
        config_class=_CONFIG_FOR_DOC,
        expected_output=_EXPECTED_OUTPUT_SHAPE,
    )
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        query_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # decoder outputs consists of (dec_features, past_key_value, dec_hidden, dec_attn)
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            head_mask=head_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            query_embeds=query_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        if not return_dict:
            return decoder_outputs

        return BaseModelOutputWithPast(
            last_hidden_state=decoder_outputs.last_hidden_state,
            past_key_values=decoder_outputs.past_key_values,
            hidden_states=decoder_outputs.hidden_states,
            attentions=decoder_outputs.attentions,
        )


class OPTForCausalLM(OPTPreTrainedModel):
    _keys_to_ignore_on_load_missing = [r"lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = OPTModel(config)

        # the lm_head weight is automatically tied to the embed tokens weight
        self.lm_head = nn.Linear(
            config.word_embed_proj_dim, config.vocab_size, bias=False
        )

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.decoder.embed_tokens

    def set_input_embeddings(self, value):
        self.model.decoder.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model.decoder = decoder

    def get_decoder(self):
        return self.model.decoder

    @replace_return_docstrings(
        output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC
    )
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        query_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        reduction: Optional[str] = "mean",
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you
                provide it.

                Indices can be obtained using [`OPTTokenizer`]. See [`PreTrainedTokenizer.encode`] and
                [`PreTrainedTokenizer.__call__`] for details.

                [What are input IDs?](../glossary#input-ids)
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

                - 1 for tokens that are **not masked**,
                - 0 for tokens that are **masked**.

                [What are attention masks?](../glossary#attention-mask)
            head_mask (`torch.Tensor` of shape `(num_hidden_layers, num_attention_heads)`, *optional*):
                Mask to nullify selected heads of the attention modules. Mask values selected in `[0, 1]`:

                - 1 indicates the head is **not masked**,
                - 0 indicates the head is **masked**.

            past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
                Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of
                shape `(batch_size, num_heads, sequence_length, embed_size_per_head)`) and 2 additional tensors of
                shape `(batch_size, num_heads, encoder_sequence_length, embed_size_per_head)`. The two additional
                tensors are only required when the model is used as a decoder in a Sequence to Sequence model.

                Contains pre-computed hidden-states (key and values in the self-attention blocks and in the
                cross-attention blocks) that can be used (see `past_key_values` input) to speed up sequential decoding.

                If `past_key_values` are used, the user can optionally input only the last `decoder_input_ids` (those
                that don't have their past key value states given to this model) of shape `(batch_size, 1)` instead of
                all `decoder_input_ids` of shape `(batch_size, sequence_length)`.
            inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
                Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation.
                This is useful if you want more control over how to convert `input_ids` indices into associated vectors
                than the model's internal embedding lookup matrix.
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            output_hidden_states (`bool`, *optional*):
                Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors
                for more detail.
            return_dict (`bool`, *optional*):
                Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.

        Returns:

        Example:

        ```python
        >>> from transformers import GPT2Tokenizer, OPTForCausalLM

        >>> model = OPTForCausalLM.from_pretrained("facebook/opt-350m")
        >>> tokenizer = GPT2Tokenizer.from_pretrained("facebook/opt-350m")

        >>> prompt = "Hey, are you consciours? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you consciours? Can you talk to me?\nI'm not consciours, but I can talk to you."
        ```"""

        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            head_mask=head_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            query_embeds=query_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )



        loss = None
        #print('i am good boy')
        #print(outputs[0].shape)
        #print(outputs[0])

        return CausalLMOutputWithPast(
            loss=loss,
            logits=outputs[0],
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids=None,
        query_embeds=None,
        past=None,
        attention_mask=None,
        use_cache=None,
        **kwargs,
    ):
        # if model is used as a decoder in encoder-decoder model, the decoder attention mask is created on the fly
        if attention_mask is None:
            if input_ids is not None:
                attention_mask = input_ids.new_ones(input_ids.shape)
        if past:
            input_ids = input_ids[:, -1:]
            query_embeds = None
        # first step, decoder_cached_states are empty
        return {
            "input_ids": input_ids,
            "query_embeds": query_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past,
            "use_cache": use_cache,
        }

    @staticmethod
    def _reorder_cache(past, beam_idx):
        reordered_past = ()
        for layer_past in past:
            reordered_past += (
                tuple(
                    past_state.index_select(0, beam_idx) for past_state in layer_past
                ),
            )
        return reordered_past

from typing import Optional, List
from timeit import default_timer as timer
import argparse
from datetime import datetime
import os
from os.path import join
import json
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings("ignore")




torch.autograd.set_detect_anomaly(True)

"""# Running Model"""

import argparse
from os.path import join
import json
import numpy as np
import torch


def postprocessScanpaths(trajs):
    # convert actions to scanpaths
    scanpaths = []
    for traj in trajs:
        task_name, img_name, condition, subject, fixs = traj
        scanpaths.append({
            'X': fixs[:, 1],
            'Y': fixs[:, 0],
            'T': fixs[:, 2],
            'subject':subject,
            'name': img_name,
            'task': task_name,
            'condition': condition
        })
    return scanpaths

from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")



def run_model(model, src, task, device = "cuda", im_h=8, im_w=8, patch_size = 16, num_samples = 1):
    src = src.to(device)
    task =task
    firstfix = torch.tensor([(im_h//2)*patch_size, (im_w//2)*patch_sicudze]).unsqueeze(0)
    with torch.no_grad():
        token_prob, ys, xs, ts = model(src = src, tgt = firstfix, task = task)
    token_prob = token_prob.detach().cpu().numpy()
    ys = ys.cpu().detach().numpy()
    xs = xs.cpu().detach().numpy()
    ts = ts.cpu().detach().numpy()
    scanpaths = []
    for i in range(num_samples):
        ys_i = [(im_h//2) * patch_size] + list(ys[:, i, 0])[1:]
        xs_i = [(im_w//2) * patch_size] + list(xs[:, i, 0])[1:]
        ts_i = list(ts[:, i, 0])
        token_type = [0] + list(np.argmax(token_prob[:, i, :], axis=-1))[1:]
        scanpath = []
        for tok, y, x, t in zip(token_type, ys_i, xs_i, ts_i):
            if tok == 0:
                scanpath.append([y,x,t])
            else:
                break
        scanpaths.append(np.array(scanpath))

    return scanpaths


def test(args):
    trained_model = args.model_root
    #device = torch.device('cpu')
    device = torch.device('cuda:{}'.format(args.cuda))
    transformer = Transformer(num_encoder_layers=args.num_encoder, nhead = args.nhead, d_model = args.hidden_dim, num_decoder_layers=args.num_decoder, dim_feedforward = args.hidden_dim, img_hidden_dim = args.img_hidden_dim, lm_dmodel = args.lm_hidden_dim, device = device).to(device)

    model = medgaze(transformer = transformer, spatial_dim = (args.im_h, args.im_w), max_len = args.max_len, device = device).to(device)
    model.load_state_dict(torch.load(trained_model, map_location=device)['model'])
    model.eval()

    dataset_root = args.dataset_dir
    img_ftrs_dir = args.img_ftrs_dir
    max_len = args.max_len

    fixation_path = join(dataset_root, args.valid_file)

    with open(fixation_path) as json_file:
        human_scanpaths = json.load(json_file)
    test_target_trajs =  human_scanpaths
    #print(test_target_trajs)
    test_task_img_pairs = np.unique([traj['task'] + '_' + traj['name'] + '_' + traj['condition'] for traj in test_target_trajs])
    embedding_dict = x

    pred_list = []
    #print('Generating {} scanpaths per test case...'.format(1))
    #for target_traj in test_target_trajs:
    #task_name, name, condition = target_traj.split('_')
            #vb=Blip2ImageTrainProcessor.from_config()

     from PIL import Image
     print(target_traj['name'])
     file_path = join(img_ftrs_dir, target_traj['name'].replace('jpg', 'pth'))
     if not os.path.exists(file_path):
          print(f"Warning: File not found: {file_path}")
     image_ftrs = torch.load(file_path).unsqueeze(0)
     #image_ftrs = torch.load(join(img_ftrs_dir, target_traj['name'].replace('jpg','pth'))).unsqueeze(0)
     task_emb = [x.item()[target_traj['name'][:-4]]]
     scanpaths = run_model(model=model, src=image_ftrs, task=task_emb, device=device, num_samples=1)
     print("#####################################################################")
     print(len(scanpaths))
     print(len(scanpaths[0]))
     print("##########################################")
     for idx, scanpath in enumerate(scanpaths):
          print(scanpath)
          pred_list.append((target_traj['task'], target_traj['name'], target_traj['condition'], idx+1, scanpath))

    predictions = postprocessScanpaths(pred_list)
    return predictions
    print(predictions)
    torch.save(predictions,'norm_prednew.pth')



#seed_everything(args.seed)
import pandas as pd
args=pd.Series(args)
predict=test(args)
print('Sequence Score : {:.3f}, Sequence Score with Duration : {:.3f}'.format(seq_score, seq_score_t))

"""```
# This is formatted as code
```

# Visualizing Radiology Images

```
# This is formatted as code
```

# Generating Videos/frames
"""

import numpy as np
import cv2
import os

def generate_gaussian_heatmap_frames(scanpath, dicom_id, cxr_path, export_folder, sigma=150):
    image = cv2.imread(cxr_path)
    image = cv2.resize(image, (512, 512))
    height, width = image.shape[:2]

    case_folder = os.path.join(export_folder, dicom_id)
    os.makedirs(case_folder, exist_ok=True)

    # Pre-compute coordinate grids
    yy, xx = np.mgrid[0:height, 0:width]

    for i, (y, x, t) in enumerate(scanpath):
        # scanpath coords are in 128-space; scale to 512
        x_px = x * 4
        y_px = y * 4

        # 2D Gaussian centered at (x_px, y_px)
        gaussian = np.exp(-((xx - x_px)**2 + (yy - y_px)**2) / (2 * sigma**2))
        gaussian_norm = (gaussian / gaussian.max() * 255).astype(np.uint8)

        # Colorize with JET, blend onto CXR
        heatmap_colored = cv2.applyColorMap(gaussian_norm, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 0.6, heatmap_colored, 0.4, 0)

        frame_path = os.path.join(case_folder, f'{i}_frame.png')
        cv2.imwrite(frame_path, overlay)

    print(f'Saved {len(scanpath)} Gaussian heatmap frames to {case_folder}')

def generate_heatmap_frames(scanpath, dicom_id, cxr_path, export_folder, radius=20):
    image = cv2.imread(cxr_path)
    image = cv2.resize(image, (512, 512))
    height, width = image.shape[:2]

    case_folder = os.path.join(export_folder, dicom_id)
    os.makedirs(case_folder, exist_ok=True)

    for i, (y, x, t) in enumerate(scanpath):
        x_px = int(x * 4)
        y_px = int(y * 4)
        x_px = max(0, min(x_px, width - 1))
        y_px = max(0, min(y_px, height - 1))

        frame = image.copy()

        # Draw transparent red dot using overlay blend
        overlay = frame.copy()
        cv2.circle(overlay, (x_px, y_px), radius, (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)  # 0.4 = 40% opacity

        # White border (fully opaque)
        cv2.circle(frame, (x_px, y_px), radius, (255, 255, 255), 2)

        frame_path = os.path.join(case_folder, f'{i}_frame.png')
        cv2.imwrite(frame_path, frame)

    print(f'Saved {len(scanpath)} frames to {case_folder}')


def create_video(dicom_id, heatmap_folder, scanpath, output_path, base_fps=30, duration_per_frame=1.0):
    case_folder = os.path.join(heatmap_folder, dicom_id)

    first_frame = cv2.imread(os.path.join(case_folder, '0_frame.png'))
    h, w = first_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, base_fps, (w, h))

    num_frames = int(duration_per_frame * base_fps)

    for frame_idx in range(len(scanpath)):
        frame_path = os.path.join(case_folder, f'{frame_idx}_frame.png')
        frame = cv2.imread(frame_path)

        if frame is None:
            print(f'Missing frame {frame_idx}')
            continue

        for _ in range(num_frames):
            out.write(frame)

    out.release()
    print(f'Video saved to {output_path}')


# ── All scanpaths (5 new cases) ───────────────────────────────
all_scanpaths = {
    'a28cb755-423caf3b-13530617-03aaff16-5ca9a2b3': np.array([
        [6.40000000e+01, 6.40000000e+01, 0.00000000e+00],
        [5.06871796e+01, 7.20358353e+01, 1.91804767e-01],
        [5.24625092e+01, 7.69026718e+01, 1.99652076e-01],
        [4.59554596e+01, 7.64710159e+01, 2.05575675e-01],
        [4.41348877e+01, 7.58576050e+01, 3.09527755e-01],
        [3.64404411e+01, 7.97941360e+01, 3.28222305e-01],
        [4.92933159e+01, 6.79706116e+01, 2.61710912e-01],
        [6.03801460e+01, 5.27336121e+01, 2.30887696e-01],
        [4.90096817e+01, 7.19260025e+01, 2.68591970e-01],
        [6.42942810e+01, 7.96087494e+01, 1.32957727e-01],
        [6.40297394e+01, 8.42755280e+01, 9.02802572e-02],
        [4.81303215e+01, 9.18512039e+01, 2.97751755e-01],
        [3.51224785e+01, 8.13778534e+01, 2.90671259e-01],
        [2.74169407e+01, 7.35418625e+01, 2.83192903e-01],
        [3.10852795e+01, 7.92898178e+01, 2.74507463e-01],
        [4.29843712e+01, 5.02780037e+01, 3.18398088e-01],
        [4.44201698e+01, 7.48312683e+01, 3.19023758e-01],
        [6.57152328e+01, 9.83457413e+01, 2.97033370e-01],
        [4.82442932e+01, 7.26395340e+01, 1.37291357e-01],
        [3.28948631e+01, 8.07824020e+01, 1.90096483e-01],
        [3.21553192e+01, 6.87242584e+01, 2.67487675e-01],
        [3.15699387e+01, 7.13472900e+01, 2.73659945e-01],
        [4.28061867e+01, 7.23355789e+01, 1.66427493e-01],
        [3.76418800e+01, 8.23746719e+01, 2.01258481e-01],
        [2.77981319e+01, 8.43158493e+01, 2.99522042e-01],
        [2.95194798e+01, 8.51090088e+01, 2.72108972e-01],
        [4.27392960e+01, 4.46845322e+01, 2.58070201e-01],
        [4.20062408e+01, 4.59977531e+01, 3.30191225e-01],
        [4.14565544e+01, 4.70815468e+01, 2.93294996e-01],
        [4.08696442e+01, 7.85312881e+01, 2.00753003e-01],
        [4.19087830e+01, 8.86328812e+01, 9.44987312e-02],
    ]),

    'dba44634-aaacc2cf-bb2d29ac-6c5b1c34-9bd61e6e': np.array([
        [6.40000000e+01, 6.40000000e+01, 9.83451307e-02],
        [5.38994255e+01, 7.00025787e+01, 2.62446553e-01],
        [6.35302773e+01, 8.09742966e+01, 1.83133379e-01],
        [5.42129593e+01, 7.80236740e+01, 3.11262310e-01],
        [5.01082726e+01, 7.53137207e+01, 3.48134041e-01],
        [5.87081299e+01, 8.71461029e+01, 2.96390742e-01],
        [7.22614517e+01, 5.59627876e+01, 6.70144409e-02],
        [7.33840790e+01, 9.72645264e+01, 1.79196939e-01],
        [5.67064667e+01, 8.44886780e+01, 3.48321229e-01],
        [5.24232788e+01, 8.12070770e+01, 3.55776399e-01],
        [6.01045418e+01, 8.32995300e+01, 2.23504022e-01],
        [6.43185501e+01, 8.52354279e+01, 1.17172331e-01],
        [6.45108261e+01, 9.96544037e+01, 1.60847828e-01],
        [6.23400688e+01, 1.05954094e+02, 2.53396362e-01],
        [4.94733315e+01, 9.92586899e+01, 2.01722115e-01],
        [6.51688461e+01, 6.23615685e+01, 2.39349961e-01],
        [6.93429489e+01, 8.14793320e+01, 1.21829726e-01],
        [7.91369019e+01, 1.03591637e+02, 1.64422959e-01],
        [7.61333618e+01, 9.98713150e+01, 1.81655020e-01],
        [7.97779083e+01, 8.00130920e+01, 1.37566105e-01],
        [6.91180496e+01, 9.80780182e+01, 1.51471615e-01],
        [8.28059921e+01, 1.10719002e+02, 2.06080943e-01],
        [7.33870316e+01, 1.00494011e+02, 1.40589282e-01],
        [7.10374908e+01, 9.44858627e+01, 1.17080539e-01],
        [6.93064728e+01, 9.16599503e+01, 2.37212509e-01],
        [6.85208054e+01, 8.44881287e+01, 1.24356583e-01],
        [7.77185822e+01, 7.25801392e+01, 1.24276355e-01],
        [8.49061584e+01, 7.26098862e+01, 2.61200041e-01],
        [7.55633545e+01, 6.17417870e+01, 2.00807527e-01],
        [7.99322357e+01, 7.33190689e+01, 8.64222795e-02],
        [7.37088699e+01, 5.32855301e+01, 8.02158043e-02],
        [7.39375076e+01, 5.69799156e+01, 8.15702155e-02],
        [7.72463608e+01, 3.86685257e+01, 2.65024155e-01],
        [8.63306274e+01, 5.68026085e+01, 6.37886375e-02],
        [7.42242966e+01, 3.55248299e+01, 2.74187207e-01],
        [7.25577850e+01, 6.27645111e+01, 0.00000000e+00],
        [7.52001343e+01, 7.72935486e+01, 0.00000000e+00],
        [8.02036285e+01, 2.92895679e+01, 3.29273611e-01],
        [7.67088089e+01, 9.02635651e+01, 8.66858661e-03],
        [7.39605942e+01, 5.77123489e+01, 2.08208244e-02],
        [6.18284798e+01, 3.94759636e+01, 2.33690038e-01],
    ]),

    '748991dc-fb330cd1-fc203d00-b89b5ccb-7995b475': np.array([
        [6.40000000e+01, 6.40000000e+01, 4.42678258e-02],
        [5.31599846e+01, 6.20097084e+01, 2.86293507e-01],
        [5.76526260e+01, 7.20159760e+01, 1.95904464e-01],
        [5.81042938e+01, 8.18968506e+01, 2.44542465e-01],
        [3.86356087e+01, 6.58215027e+01, 2.57816076e-01],
        [2.89068966e+01, 6.12928581e+01, 2.93290049e-01],
        [4.70816345e+01, 6.33589783e+01, 3.53473663e-01],
        [5.73747292e+01, 6.66703568e+01, 3.23101312e-01],
        [5.75162315e+01, 7.77741394e+01, 3.04017872e-01],
        [6.74375229e+01, 9.94241638e+01, 3.28322232e-01],
        [6.24903526e+01, 9.89551926e+01, 3.59947354e-01],
        [5.59814072e+01, 8.70155487e+01, 2.49497056e-01],
        [5.83093452e+01, 6.87720490e+01, 3.49021345e-01],
        [6.74735870e+01, 7.97737350e+01, 2.72568285e-01],
        [6.11134644e+01, 1.08691704e+02, 2.37227440e-01],
        [6.84476318e+01, 1.00460884e+02, 3.20341200e-01],
        [6.07022514e+01, 6.13120918e+01, 3.35153997e-01],
        [5.39759178e+01, 5.92333717e+01, 3.70646149e-01],
        [5.20854874e+01, 5.21651535e+01, 2.75250316e-01],
        [4.52469292e+01, 1.05968849e+02, 2.79436827e-01],
        [4.42917023e+01, 5.62174339e+01, 3.28239411e-01],
        [5.56402550e+01, 5.21628304e+01, 4.02029216e-01],
        [6.32644920e+01, 4.95975647e+01, 3.78343195e-01],
        [6.12922592e+01, 5.94945183e+01, 2.84521639e-01],
        [7.05135574e+01, 4.40024719e+01, 3.74935865e-01],
        [5.56877251e+01, 5.25807648e+01, 3.84347856e-01],
        [5.40715332e+01, 3.85658836e+01, 4.23380882e-01],
        [5.86622620e+01, 3.92612572e+01, 3.53093088e-01],
        [4.55218277e+01, 4.16228828e+01, 3.69705141e-01],
        [4.92303238e+01, 7.17341232e+01, 1.58565998e-01],
        [5.29804916e+01, 6.78005142e+01, 3.43067169e-01],
        [3.76026726e+01, 5.03243408e+01, 2.98283666e-01],
        [5.62452393e+01, 3.22448196e+01, 4.40347701e-01],
        [5.23583984e+01, 3.77303658e+01, 3.41306567e-01],
        [3.10572052e+01, 5.86615105e+01, 3.33394349e-01],
        [3.03507137e+01, 5.57273941e+01, 2.85004079e-01],
        [6.89082489e+01, 3.52167511e+01, 3.13892454e-01],
        [6.07423973e+01, 4.41428833e+01, 3.41186762e-01],
    ]),

    'b9d07ae5-876bb931-85ce766f-8dc425d4-5948363d': np.array([
        [64.        , 64.        ,  0.14218712],
        [46.83127594, 58.34124756,  0.27467415],
        [49.96409988, 62.99549866,  0.24546395],
        [49.66028976, 63.44355774,  0.24854305],
        [60.86536789, 61.1898613 ,  0.27784035],
        [71.04660797, 66.59732056,  0.10792561],
        [73.3792038 , 71.1969223 ,  0.        ],
        [63.95957565, 67.05783081,  0.26955554],
        [58.08007812, 66.71425629,  0.32747814],
        [61.27231979, 54.68352127,  0.30371621],
        [50.30852509, 67.23990631,  0.30237734],
        [46.58422089, 69.64360809,  0.31316808],
        [41.96650314, 63.28987503,  0.31355211],
        [48.75389862, 56.81738663,  0.29748207],
        [55.84638977, 51.64889145,  0.31574893],
        [51.14649963, 59.65632629,  0.30193344],
        [65.33635712, 64.48989868,  0.1920983 ],
        [73.1604538 , 62.29990768,  0.21884926],
        [61.85663986, 47.74250412,  0.3371633 ],
        [68.68382263, 56.62549591,  0.29872379],
        [68.1342926 , 83.84185028,  0.23770353],
        [55.72529602, 84.53647614,  0.2648761 ],
        [50.96617126, 73.93187714,  0.17383598],
        [50.34978485, 65.39373016,  0.3321586 ],
        [52.43894577, 55.49496841,  0.33677721],
        [46.37083817, 55.9760437 ,  0.31486017],
        [45.16483688, 57.78779602,  0.3126629 ],
        [46.98852158, 58.46625137,  0.31497961],
        [48.195961  , 57.35406494,  0.29595026],
        [64.71265411, 57.38055801,  0.13291039],
        [63.19982529, 89.78777313,  0.11984438],
        [70.16008759, 58.34840012,  0.18015277],
        [68.19993591, 56.30014038,  0.19534788],
        [65.34610748, 44.65395355,  0.33837613],
        [61.78758621, 39.44001389,  0.34448421],
        [62.78001404, 40.18455505,  0.28654277],
        [53.28663635, 46.62970734,  0.29822934],
        [50.38254929, 52.50863647,  0.30225399],
        [43.16030502, 53.63969421,  0.30280676],
        [46.77940369, 52.05614853,  0.3107321 ],
        [44.50840378, 49.51433945,  0.33172125],
        [40.2569313 , 61.68924713,  0.30514309],
        [40.23439789, 54.94406891,  0.31018233],
        [44.52019882, 54.50853348,  0.30291277],
        [49.02598572, 57.13644409,  0.23286405],
        [48.78571701, 51.77151871,  0.25322086],
        [43.15095139, 50.8117218 ,  0.26909631],
        [56.01578903, 47.91100693,  0.26092333],
        [61.62304306, 44.0195694 ,  0.26441628],
        [44.72276306, 50.32508469,  0.31017068],
    ]),

    '5dcc63b5-8adb28b9-2d439843-cfa4d608-d49b24f5': np.array([
        [6.40000000e+01, 6.40000000e+01, 2.12772727e-01],
        [5.40637894e+01, 6.26250877e+01, 2.75154471e-01],
        [5.59438629e+01, 6.36248779e+01, 3.25059503e-01],
        [5.72167473e+01, 7.17256851e+01, 2.92316765e-01],
        [5.10658722e+01, 6.95845032e+01, 2.72055686e-01],
        [5.88233376e+01, 6.49659500e+01, 1.74356371e-01],
        [5.46622314e+01, 6.34240799e+01, 3.08985800e-01],
        [5.76356468e+01, 6.89393616e+01, 3.53599757e-01],
        [5.27508965e+01, 7.85746460e+01, 3.04907978e-01],
        [5.92619972e+01, 7.51771774e+01, 3.10380101e-01],
        [5.97688332e+01, 7.13130341e+01, 3.44596207e-01],
        [6.36136513e+01, 5.36707497e+01, 3.24140131e-01],
        [5.77618752e+01, 5.85175934e+01, 3.47171903e-01],
        [5.56946983e+01, 6.17409363e+01, 3.21973413e-01],
        [6.13853722e+01, 7.55798264e+01, 2.35569060e-01],
        [6.58748932e+01, 8.38258286e+01, 2.09964812e-01],
        [6.58343430e+01, 7.45560532e+01, 2.01042116e-01],
        [7.15199585e+01, 1.02708977e+02, 2.62223423e-01],
        [6.12556725e+01, 7.79668045e+01, 8.58783796e-02],
        [8.34827118e+01, 1.12803482e+02, 3.40854824e-01],
        [8.13161011e+01, 9.97081299e+01, 1.28811151e-01],
        [6.69658737e+01, 4.57922401e+01, 2.84168661e-01],
        [5.71815758e+01, 7.47762756e+01, 1.68776602e-01],
        [6.89337616e+01, 8.04006805e+01, 8.99652317e-02],
        [5.76807671e+01, 9.91001434e+01, 2.78182626e-01],
        [5.96790199e+01, 9.50154037e+01, 1.91281304e-01],
        [4.37922783e+01, 3.88363686e+01, 3.95607084e-01],
        [4.15727997e+01, 6.34369431e+01, 3.26993972e-01],
        [5.40528717e+01, 3.30194321e+01, 3.94513667e-01],
        [6.20521660e+01, 7.91734772e+01, 8.42984468e-02],
        [5.26551247e+01, 9.08041687e+01, 2.26555452e-01],
        [6.58873367e+01, 6.33070488e+01, 1.91315755e-01],
        [5.51835938e+01, 7.56959763e+01, 0.00000000e+00],
        [3.90684166e+01, 6.72323151e+01, 1.44277483e-01],
        [4.48961983e+01, 8.51162338e+01, 1.56872392e-01],
        [3.82692528e+01, 8.95756531e+01, 2.01203465e-01],
        [4.57607498e+01, 4.65797234e+01, 2.69121945e-01],
        [4.43602715e+01, 5.20953217e+01, 2.14163467e-01],
        [4.79027443e+01, 7.41536255e+01, 4.62318435e-02],
    ]),
}

# ── Run for all 5 cases ───────────────────────────────────────
export_folder = '/content/drive/MyDrive/heatmap_frames_gaussian'
output_folder = '/content/drive/MyDrive/videos_gaussian'

os.makedirs(export_folder, exist_ok=True)
os.makedirs(output_folder, exist_ok=True)

for dicom_id, scanpath in all_scanpaths.items():
    cxr_path = f'/content/drive/MyDrive/radai images/{dicom_id}.jpg'
    if not os.path.exists(cxr_path):
        print(f'Missing CXR: {dicom_id}')
        continue

    generate_gaussian_heatmap_frames(scanpath, dicom_id, cxr_path, export_folder, sigma=150)

    output_path = os.path.join(output_folder, f'{dicom_id}.mp4')
    create_video(dicom_id, export_folder, scanpath, output_path, base_fps=30, duration_per_frame=1.0)
    print(f'Done: {dicom_id}')

!pip install gtts pydub
!apt-get install -y ffmpeg

import numpy as np
import cv2
import os
import tempfile
from gtts import gTTS
from pydub import AudioSegment

# ── Label descriptions for TTS ────────────────────────────────
LABEL_DESCRIPTIONS = {
    'Normal heart and mediastinum': 'Normal heart and mediastinum. The cardiac silhouette and mediastinal contours appear within normal limits.',
    'Lung Opacity':                 'Lung opacity is present, indicating areas of increased density within the lung parenchyma.',
    'Pneumonia':                    'Findings are consistent with pneumonia, with consolidation visible in the affected lung zones.',
    'Effusion':                     'Pleural effusion is noted, with fluid accumulation in the pleural space.',
    'Prominent heart':              'The cardiac silhouette is prominent, suggesting cardiomegaly or increased cardiac volume.',
    'Cardiomegaly':                 'Cardiomegaly is present. The heart is enlarged beyond normal size.',
    'Edema':                        'Pulmonary edema is evident, with diffuse bilateral haziness consistent with fluid in the lung interstitium.',
    'Lung volume loss':             'Lung volume loss is observed, with reduced aeration and possible atelectasis.',
    'Lung Opacity ':                'Lung opacity is present, indicating areas of increased density within the lung parenchyma.',
}

# ── Segment definitions (from DP analysis) ───────────────────
ALL_CASES = {
    'a28cb755-423caf3b-13530617-03aaff16-5ca9a2b3': {
        'segments': [
            {'label': 'Normal heart and mediastinum', 'range': (0, 10)},
            {'label': 'Lung Opacity',                 'range': (11, 25)},
            {'label': 'Pneumonia',                    'range': (26, 28)},
            {'label': 'Effusion',                     'range': (29, 30)},
        ],
        'scanpath': np.array([
            [64.0,64.0,0.0],[50.69,72.04,0.19],[52.46,76.90,0.20],[45.96,76.47,0.21],
            [44.13,75.86,0.31],[36.44,79.79,0.33],[49.29,67.97,0.26],[60.38,52.73,0.23],
            [49.01,71.93,0.27],[64.29,79.61,0.13],[64.03,84.28,0.09],[48.13,91.85,0.30],
            [35.12,81.38,0.29],[27.42,73.54,0.28],[31.09,79.29,0.27],[42.98,50.28,0.32],
            [44.42,74.83,0.32],[65.72,98.35,0.30],[48.24,72.64,0.14],[32.89,80.78,0.19],
            [32.16,68.72,0.27],[31.57,71.35,0.27],[42.81,72.34,0.17],[37.64,82.37,0.20],
            [27.80,84.32,0.30],[29.52,85.11,0.27],[42.74,44.68,0.26],[42.01,45.99,0.33],
            [41.46,47.08,0.29],[40.87,78.53,0.20],[41.91,88.63,0.09],
        ])
    },
    'dba44634-aaacc2cf-bb2d29ac-6c5b1c34-9bd61e6e': {
        'segments': [
            {'label': 'Prominent heart', 'range': (0, 6)},
            {'label': 'Lung Opacity',    'range': (7, 16)},
            {'label': 'Pneumonia',       'range': (17, 25)},
            {'label': 'Effusion',        'range': (26, 40)},
        ],
        'scanpath': np.array([
            [64.0,64.0,0.10],[53.90,70.00,0.26],[63.53,80.97,0.18],[54.21,78.02,0.31],
            [50.11,75.31,0.35],[58.71,87.15,0.30],[72.26,55.96,0.07],[73.38,97.26,0.18],
            [56.71,84.49,0.35],[52.42,81.21,0.36],[60.10,83.30,0.22],[64.32,85.24,0.12],
            [64.51,99.65,0.16],[62.34,105.95,0.25],[49.47,99.26,0.20],[65.17,62.36,0.24],
            [69.34,81.48,0.12],[79.14,103.59,0.16],[76.13,99.87,0.18],[79.78,80.01,0.14],
            [69.12,98.08,0.15],[82.81,110.72,0.21],[73.39,100.49,0.14],[71.04,94.49,0.12],
            [69.31,91.66,0.24],[68.52,84.49,0.12],[77.72,72.58,0.12],[84.91,72.61,0.26],
            [75.56,61.74,0.20],[79.93,73.32,0.09],[73.71,53.29,0.08],[73.94,56.98,0.08],
            [77.25,38.67,0.27],[86.33,56.80,0.06],[74.22,35.52,0.27],[72.56,62.76,0.0],
            [75.20,77.29,0.0],[80.20,29.29,0.33],[76.71,90.26,0.01],[73.96,57.71,0.02],
            [61.83,39.48,0.23],
        ])
    },
    '748991dc-fb330cd1-fc203d00-b89b5ccb-7995b475': {
        'segments': [
            {'label': 'Cardiomegaly', 'range': (0, 8)},
            {'label': 'Effusion',     'range': (9, 15)},
            {'label': 'Edema',        'range': (16, 37)},
        ],
        'scanpath': np.array([
            [64.0,64.0,0.04],[53.16,62.01,0.29],[57.65,72.02,0.20],[58.10,81.90,0.24],
            [38.64,65.82,0.26],[28.91,61.29,0.29],[47.08,63.36,0.35],[57.37,66.67,0.32],
            [57.52,77.77,0.30],[67.44,99.42,0.33],[62.49,98.96,0.36],[55.98,87.02,0.25],
            [58.31,68.77,0.35],[67.47,79.77,0.27],[61.11,108.69,0.24],[68.45,100.46,0.32],
            [60.70,61.31,0.34],[53.98,59.23,0.37],[52.09,52.17,0.28],[45.25,105.97,0.28],
            [44.29,56.22,0.33],[55.64,52.16,0.40],[63.26,49.60,0.38],[61.29,59.49,0.28],
            [70.51,44.00,0.37],[55.69,52.58,0.38],[54.07,38.57,0.42],[58.66,39.26,0.35],
            [45.52,41.62,0.37],[49.23,71.73,0.16],[52.98,67.80,0.34],[37.60,50.32,0.30],
            [56.25,32.24,0.44],[52.36,37.73,0.34],[31.06,58.66,0.33],[30.35,55.73,0.29],
            [68.91,35.22,0.31],[60.74,44.14,0.34],
        ])
    },
    'b9d07ae5-876bb931-85ce766f-8dc425d4-5948363d': {
        'segments': [
            {'label': 'Lung Opacity',    'range': (0, 30)},
            {'label': 'Pneumonia',       'range': (31, 35)},
            {'label': 'Lung volume loss','range': (36, 49)},
        ],
        'scanpath': np.array([
            [64.,64.,0.14],[46.83,58.34,0.27],[49.96,62.99,0.25],[49.66,63.44,0.25],
            [60.87,61.19,0.28],[71.05,66.60,0.11],[73.38,71.20,0.0],[63.96,67.06,0.27],
            [58.08,66.71,0.33],[61.27,54.68,0.30],[50.31,67.24,0.30],[46.58,69.64,0.31],
            [41.97,63.29,0.31],[48.75,56.82,0.30],[55.85,51.65,0.32],[51.15,59.66,0.30],
            [65.34,64.49,0.19],[73.16,62.30,0.22],[61.86,47.74,0.34],[68.68,56.63,0.30],
            [68.13,83.84,0.24],[55.73,84.54,0.26],[50.97,73.93,0.17],[50.35,65.39,0.33],
            [52.44,55.49,0.34],[46.37,55.98,0.31],[45.16,57.79,0.31],[46.99,58.47,0.31],
            [48.20,57.35,0.30],[64.71,57.38,0.13],[63.20,89.79,0.12],[70.16,58.35,0.18],
            [68.20,56.30,0.20],[65.35,44.65,0.34],[61.79,39.44,0.34],[62.78,40.18,0.29],
            [53.29,46.63,0.30],[50.38,52.51,0.30],[43.16,53.64,0.30],[46.78,52.06,0.31],
            [44.51,49.51,0.33],[40.26,61.69,0.31],[40.23,54.94,0.31],[44.52,54.51,0.30],
            [49.03,57.14,0.23],[48.79,51.77,0.25],[43.15,50.81,0.27],[56.02,47.91,0.26],
            [61.62,44.02,0.26],[44.72,50.33,0.31],
        ])
    },
    '5dcc63b5-8adb28b9-2d439843-cfa4d608-d49b24f5': {
        'segments': [
            {'label': 'Lung Opacity', 'range': (0, 14)},
            {'label': 'Effusion',     'range': (15, 25)},
            {'label': 'Edema',        'range': (26, 38)},
        ],
        'scanpath': np.array([
            [64.0,64.0,0.21],[54.06,62.63,0.28],[55.94,63.62,0.33],[57.22,71.73,0.29],
            [51.07,69.58,0.27],[58.82,64.97,0.17],[54.66,63.42,0.31],[57.64,68.94,0.35],
            [52.75,78.57,0.30],[59.26,75.18,0.31],[59.77,71.31,0.34],[63.61,53.67,0.32],
            [57.76,58.52,0.35],[55.69,61.74,0.32],[61.39,75.58,0.24],[65.87,83.83,0.21],
            [65.83,74.56,0.20],[71.52,102.71,0.26],[61.26,77.97,0.09],[83.48,112.80,0.34],
            [81.32,99.71,0.13],[66.97,45.79,0.28],[57.18,74.78,0.17],[68.93,80.40,0.09],
            [57.68,99.10,0.28],[59.68,95.02,0.19],[43.79,38.84,0.40],[41.57,63.44,0.33],
            [54.05,33.02,0.39],[62.05,79.17,0.08],[52.66,90.80,0.23],[65.89,63.31,0.19],
            [55.18,75.70,0.0],[39.07,67.23,0.14],[44.90,85.12,0.16],[38.27,89.58,0.20],
            [45.76,46.58,0.27],[44.36,52.10,0.21],[47.90,74.15,0.05],
        ])
    },
}

# ── Helpers ───────────────────────────────────────────────────

def make_gaussian_heatmap(coords_128, h=512, w=512, sigma=60):
    """Average Gaussian heatmap over a list of (y,x) in 128-space."""
    yy, xx = np.mgrid[0:h, 0:w]
    accum = np.zeros((h, w), dtype=np.float32)
    for (y, x) in coords_128:
        xp, yp = x * 4, y * 4
        g = np.exp(-((xx - xp)**2 + (yy - yp)**2) / (2 * sigma**2))
        accum += g
    accum /= (accum.max() + 1e-8)
    return accum  # [0,1]

def heatmap_to_color(heatmap_01):
    h8 = (heatmap_01 * 255).astype(np.uint8)
    return cv2.applyColorMap(h8, cv2.COLORMAP_JET)

def draw_fixation(frame, y_128, x_128, radius=14, alpha=0.45):
    xp = int(x_128 * 4)
    yp = int(y_128 * 4)
    xp = np.clip(xp, 0, frame.shape[1]-1)
    yp = np.clip(yp, 0, frame.shape[0]-1)
    overlay = frame.copy()
    cv2.circle(overlay, (xp, yp), radius, (0, 0, 255), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.circle(frame, (xp, yp), radius, (255, 255, 255), 2)
    return frame

def put_label_text(frame, label, description=None):
    """Draw label bar at top and description at bottom."""
    h, w = frame.shape[:2]
    # Top label bar
    bar_h = 48
    cv2.rectangle(frame, (0, 0), (w, bar_h), (20, 20, 20), -1)
    cv2.putText(frame, label, (14, 33),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 220, 60), 2, cv2.LINE_AA)
    # Bottom description bar
    if description:
        lines = []
        words = description.split()
        line = ''
        for word in words:
            test = (line + ' ' + word).strip()
            if cv2.getTextSize(test, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0] < w - 20:
                line = test
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
        desc_h = 28 * len(lines) + 12
        cv2.rectangle(frame, (0, h - desc_h), (w, h), (20, 20, 20), -1)
        for li, ln in enumerate(lines):
            cv2.putText(frame, ln, (10, h - desc_h + 22 + li * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)
    return frame

def make_tts_audio(text, path):
    tts = gTTS(text=text, lang='en', slow=False)
    tts.save(path)

def get_audio_duration_ms(path):
    audio = AudioSegment.from_mp3(path)
    return len(audio)  # ms

def build_silent_audio(duration_ms, path):
    silence = AudioSegment.silent(duration=int(duration_ms))
    silence.export(path, format='mp3')

def concat_audio(audio_paths, output_path):
    combined = AudioSegment.empty()
    for p in audio_paths:
        combined += AudioSegment.from_mp3(p)
    combined.export(output_path, format='mp3')

def mp3_to_wav(mp3_path, wav_path):
    audio = AudioSegment.from_mp3(mp3_path)
    audio.export(wav_path, format='wav')


# ── Main video builder ────────────────────────────────────────

def generate_case_video(dicom_id, case_data, cxr_path, output_path,
                         base_fps=30, min_fixation_sec=0.15,
                         heatmap_alpha=0.38):

    image = cv2.imread(cxr_path)
    if image is None:
        print(f'  [SKIP] Cannot read image: {cxr_path}')
        return
    image = cv2.resize(image, (512, 512))

    scanpath = case_data['scanpath']
    segments = case_data['segments']

    # ── Build segment lookup: fixation_idx -> segment index ──
    fix_to_seg = {}
    for si, seg in enumerate(segments):
        s, e = seg['range']
        for fi in range(s, e + 1):
            fix_to_seg[fi] = si

    # ── Pre-compute per-segment mean heatmaps ────────────────
    seg_heatmaps = []
    for seg in segments:
        s, e = seg['range']
        coords = [(scanpath[fi, 0], scanpath[fi, 1]) for fi in range(s, e + 1)]
        hm = make_gaussian_heatmap(coords)
        seg_heatmaps.append(hm)

    # ── TTS: generate one mp3 per segment ────────────────────
    tmpdir = tempfile.mkdtemp()
    seg_audio_paths = []
    seg_audio_durations_ms = []

    for si, seg in enumerate(segments):
        label = seg['label']
        desc  = LABEL_DESCRIPTIONS.get(label, label + '.')
        text  = f'{label}. {desc}'
        mp3   = os.path.join(tmpdir, f'seg_{si}.mp3')
        make_tts_audio(text, mp3)
        dur   = get_audio_duration_ms(mp3)
        seg_audio_paths.append(mp3)
        seg_audio_durations_ms.append(dur)
        print(f'  TTS [{label}]: {dur/1000:.2f}s')

    # ── Determine video frames per fixation ──────────────────
    # Each fixation shown for its own t value (min enforced)
    # t=0 fixations get min_fixation_sec
    fix_durations_sec = []
    for fi in range(len(scanpath)):
        t = scanpath[fi, 2]
        dur = max(t, min_fixation_sec) if t > 0 else min_fixation_sec
        fix_durations_sec.append(dur)

    # Total video duration per segment (max of fixation time vs TTS time)
    seg_fix_durations = []
    for seg in segments:
        s, e = seg['range']
        total = sum(fix_durations_sec[s:e+1])
        seg_fix_durations.append(total)

    # For each segment, video must last at least as long as TTS audio
    seg_video_durations_sec = []
    for si, seg in enumerate(segments):
        tts_sec  = seg_audio_durations_ms[si] / 1000.0
        fix_sec  = seg_fix_durations[si]
        seg_video_durations_sec.append(max(tts_sec, fix_sec))

    total_video_sec = sum(seg_video_durations_sec)
    print(f'  Total video duration: {total_video_sec:.2f}s')

    # ── Write video frames ────────────────────────────────────
    tmp_video = os.path.join(tmpdir, 'video_no_audio.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(tmp_video, fourcc, base_fps, (512, 512))

    # ── Intro: show clean CXR for 2.5 seconds ────────────────
    intro_sec    = 2.5
    intro_frames = int(intro_sec * base_fps)
    for _ in range(intro_frames):
        out.write(image.copy())

    # Build matching silence for intro
    intro_silence_path = os.path.join(tmpdir, 'intro_silence.mp3')
    build_silent_audio(intro_sec * 1000, intro_silence_path)
    padded_audio_paths = [intro_silence_path]  # prepend before segment audio

    for si, seg in enumerate(segments):
        label    = seg['label']
        desc     = LABEL_DESCRIPTIONS.get(label, label + '.')
        s, e     = seg['range']
        hm_color = heatmap_to_color(seg_heatmaps[si])
        seg_total_frames = int(seg_video_durations_sec[si] * base_fps)

        # --- Distribute fixation frames within segment ---
        fix_frame_counts = []
        fix_sec_list = fix_durations_sec[s:e+1]
        fix_total_sec = sum(fix_sec_list)

        for fi_rel, fd in enumerate(fix_sec_list):
            # Scale fixation duration proportionally if TTS is longer
            if fix_total_sec > 0:
                proportion = fd / fix_total_sec
            else:
                proportion = 1.0 / len(fix_sec_list)
            frames = max(1, int(proportion * seg_total_frames))
            fix_frame_counts.append(frames)

        # Adjust last fixation to hit exact total
        current_total = sum(fix_frame_counts)
        fix_frame_counts[-1] += (seg_total_frames - current_total)
        fix_frame_counts[-1] = max(1, fix_frame_counts[-1])

        # --- Render each fixation ---
        rendered = 0
        for fi_rel, fi in enumerate(range(s, e + 1)):
            n_frames = fix_frame_counts[fi_rel]
            y_128, x_128 = scanpath[fi, 0], scanpath[fi, 1]

            for f in range(n_frames):
                frame = image.copy()

                # Heatmap overlay (always on during this segment)
                frame = cv2.addWeighted(frame, 1 - heatmap_alpha,
                                        hm_color, heatmap_alpha, 0)

                # Draw fixation dot
                frame = draw_fixation(frame, y_128, x_128)

                # Label + description text
                frame = put_label_text(frame, label, desc)

                out.write(frame)
                rendered += 1

        # Pad remaining frames if seg_total_frames > rendered (shouldn't happen but safety)
        while rendered < seg_total_frames:
            frame = image.copy()
            frame = cv2.addWeighted(frame, 1 - heatmap_alpha,
                                    hm_color, heatmap_alpha, 0)
            frame = draw_fixation(frame, scanpath[e, 0], scanpath[e, 1])
            frame = put_label_text(frame, label, desc)
            out.write(frame)
            rendered += 1

    out.release()

    # ── Build combined audio (TTS + silence padding per segment) ──
    # Note: padded_audio_paths already initialized above with intro silence
    for si in range(len(segments)):
        tts_ms   = seg_audio_durations_ms[si]
        vid_ms   = seg_video_durations_sec[si] * 1000
        pad_ms   = max(0, vid_ms - tts_ms)

        seg_mp3  = seg_audio_paths[si]
        if pad_ms > 100:
            silence_path = os.path.join(tmpdir, f'silence_{si}.mp3')
            build_silent_audio(pad_ms, silence_path)
            padded_mp3 = os.path.join(tmpdir, f'padded_{si}.mp3')
            combined = AudioSegment.from_mp3(seg_mp3) + AudioSegment.from_mp3(silence_path)
            combined.export(padded_mp3, format='mp3')
            padded_audio_paths.append(padded_mp3)
        else:
            padded_audio_paths.append(seg_mp3)

    final_mp3 = os.path.join(tmpdir, 'final_audio.mp3')
    concat_audio(padded_audio_paths, final_mp3)

    final_wav = os.path.join(tmpdir, 'final_audio.wav')
    mp3_to_wav(final_mp3, final_wav)

    # ── Mux video + audio with ffmpeg ────────────────────────
    cmd = (
        f'ffmpeg -y -i "{tmp_video}" -i "{final_wav}" '
        f'-c:v libx264 -c:a aac -shortest "{output_path}" '
        f'-loglevel error'
    )
    ret = os.system(cmd)
    if ret != 0:
        # Fallback: copy video without audio
        import shutil
        shutil.copy(tmp_video, output_path)
        print(f'  [WARN] ffmpeg mux failed — saved video without audio')
    else:
        print(f'  Saved: {output_path}')


# ── Run ───────────────────────────────────────────────────────

if __name__ == '__main__':
    cxr_dir    = '/content/drive/MyDrive/radai images'
    output_dir = '/content/drive/MyDrive/videos_labeled'
    os.makedirs(output_dir, exist_ok=True)

    for dicom_id, case_data in ALL_CASES.items():
        cxr_path = os.path.join(cxr_dir, f'{dicom_id}.jpg')
        if not os.path.exists(cxr_path):
            print(f'Missing CXR: {dicom_id}')
            continue

        output_path = os.path.join(output_dir, f'{dicom_id}.mp4')
        print(f'\nProcessing: {dicom_id}')
        generate_case_video(dicom_id, case_data, cxr_path, output_path)

    print('\nAll done.')

!zip -r myfolder.zip /content/drive/MyDrive/videos

"""# IOU and  CC  Calculation for different combination of data"""

import os
import json
size=128
fixation_path = args.valid_file

with open(fixation_path) as json_file:
        human_scanpaths = json.load(json_file)

new_dictv = {item['name']:item for item in human_scanpaths}
new_dictp = {item['name']:item for item in predict}

iou_mean1=[]
nss_mean1=[]
cc_mean1=[]
for ipt in range(50, 51):
            iou_score=[]
            nss_score=[]
            cc_score=[]
            for rt in new_dictv.items() :
                        did= rt[0]
                        inp=[]
                        #i=0
                        for i in range(len(list(new_dictp[did]['X']))):
                             inp.append([list(new_dictp[did]['X'])[i],list(new_dictp[did]['Y'])[i],list(new_dictp[did]['T'])[i]])
                        #stop=len(inp)
                        heatp=heatmap(inp,ipt)
                        inp=[]
                        #new_dict=new_dictp[0]
                        i=0
                        for i in range(len(list(new_dictv[did]['X']))):
                             inp.append([list(new_dictv[did]['X'])[i],list(new_dictv[did]['Y'])[i],list(new_dictv[did]['T'])[i]])
                        #if len(inp)>50:
                        #    continue
                        heatv=heatmap(inp,ipt)
                        we=heatv.copy()
                        i=0
                        #heatp[heatp > 0] = 1
                        #heatv[heatv > 0] = 1
                        for i in range(size):
                            for j in range(size):

                                    if we[i,j]>0:
                                            #print('g')
                                            we[i,j]=1
                                    else:
                                            we[i,j]=0


                        gt= we.copy()
                        we=heatp.copy()
                        for i in range(size):
                            for j in range(size):

                                    if we[i,j]>0:
                                            #print('g')
                                            we[i,j]=1
                                    else:
                                            we[i,j]=0
                        prediction= we.copy()
                        #gt=heatv
                        #prediction=heatp
                        #print(type(nss(gt, prediction)))
                        if math.isnan(nss(gt, prediction)):
                                    #print('ff')
                                    nss_score.append(0)
                        else:
                                    nss_score.append(nss(gt, prediction))
                        if math.isnan(cc(gt, prediction)):
                                    #print(cc(gt, prediction))
                                    cc_score.append(0)
                        else:
                                    cc_score.append(cc(gt, prediction))
                        intersection = np.logical_and(gt, prediction)
                        union = np.logical_or(gt, prediction)
                        iou_scor = np.sum(intersection) / np.sum(union)
                        iou_score.append(iou_scor)
            iou_mean1.append(np.mean(np.array(iou_score)))
            nss_mean1.append(np.mean(np.array(nss_score)))
            cc_mean1.append(np.mean(np.array(cc_score)))

cc_mean1

import pylab as plt
plt.plot(iou_mean1)
plt.xlabel('Spread')
plt.ylabel('Score')
plt.legend('nIoU')
plt.plot(cc_mean1)
plt.legend('nCC')