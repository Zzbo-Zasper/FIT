import torch
import torch.nn as nn
from layer import *
from model import *
from torch.nn import functional as F, Parameter

'''We have hidden some of the core code; we will upload the complete code to GitHub after the review process is completed.'''
class FIT(nn.Module):
    def __init__(
            self,
            num_ent,
            num_rel,
            ent_vis_mask,
            ent_txt_mask,
            dim_str,
            num_head,
            dim_hid,
            num_layer_enc_ent,
            num_layer_enc_rel,
            num_layer_dec,
            dropout=0.1,
            emb_dropout=0.6,
            vis_dropout=0.1,
            txt_dropout=0.1,
            visual_token_index=None,
            text_token_index=None,
            score_function="tucker"
    ):
        super(FIT, self).__init__()
        self.dim_str = dim_str
        self.num_head = num_head
        self.dim_hid = dim_hid
        self.num_ent = num_ent
        self.num_rel = num_rel

        visual_tokens = torch.load("../tokens/visual.pth")
        textual_tokens = torch.load("tokens/textual.pth")
        self.visual_token_index = visual_token_index
        self.visual_token_embedding = nn.Embedding.from_pretrained(visual_tokens).requires_grad_(False)
        self.text_token_index = text_token_index
        self.text_token_embedding = nn.Embedding.from_pretrained(textual_tokens).requires_grad_(False)
        self.score_function = score_function

        self.visual_token_embedding.requires_grad_(False)
        self.text_token_embedding.requires_grad_(False)

        false_ents = torch.full((self.num_ent, 1), False).cuda()
        self.ent_mask = torch.cat([false_ents, false_ents, false_ents], dim=1)
        self.ent_mask_vis = torch.cat([false_ents, false_ents, ent_vis_mask], dim=1)
        self.ent_mask_txt = torch.cat([false_ents, false_ents, ent_txt_mask], dim=1)

        false_rels = torch.full((self.num_rel, 1), False).cuda()
        self.rel_mask = torch.cat([false_rels, false_rels], dim=1)

        self.ent_token = nn.Parameter(torch.Tensor(1, 1, dim_str))
        self.rel_token = nn.Parameter(torch.Tensor(1, 1, dim_str))
        self.ent_embeddings = nn.Parameter(torch.Tensor(num_ent, 1, dim_str))
        self.rel_embeddings = nn.Parameter(torch.Tensor(num_rel, 1, dim_str))
        self.lp_token = nn.Parameter(torch.Tensor(1, dim_str))

        self.str_ent_ln = nn.LayerNorm(dim_str)
        self.str_rel_ln = nn.LayerNorm(dim_str)
        self.vis_ln = nn.LayerNorm(dim_str)
        self.txt_ln = nn.LayerNorm(dim_str)

        self.embdr = nn.Dropout(p=emb_dropout)
        self.visdr = nn.Dropout(p=vis_dropout)
        self.txtdr = nn.Dropout(p=txt_dropout)

        self.pos_str_ent = nn.Parameter(torch.Tensor(1, 1, dim_str))
        self.pos_vis_ent = nn.Parameter(torch.Tensor(1, 1, dim_str))
        self.pos_txt_ent = nn.Parameter(torch.Tensor(1, 1, dim_str))

        self.a = nn.Parameter(torch.Tensor(1, 1, dim_str))
        self.b = nn.Parameter(torch.Tensor(1, 1, dim_str))
        self.c = nn.Parameter(torch.Tensor(1, 1, dim_str))

        self.pos_str_rel = nn.Parameter(torch.Tensor(1, 1, dim_str))
        self.pos_vis_rel = nn.Parameter(torch.Tensor(1, 1, dim_str))
        self.pos_txt_rel = nn.Parameter(torch.Tensor(1, 1, dim_str))

        self.pos_head = nn.Parameter(torch.Tensor(1, 1, dim_str))
        self.pos_rel = nn.Parameter(torch.Tensor(1, 1, dim_str))
        self.pos_tail = nn.Parameter(torch.Tensor(1, 1, dim_str))

        self.proj_ent_vis = nn.Linear(32, dim_str)
        self.proj_ent_txt = nn.Linear(768, dim_str)

        ent_encoder_layer_str = nn.TransformerEncoderLayer(dim_str, num_head, dim_hid, dropout, batch_first=True)
        self.ent_encoder = nn.TransformerEncoder(ent_encoder_layer_str, num_layer_enc_ent)
        ent_encoder_layer_vis = nn.TransformerEncoderLayer(dim_str, num_head, dim_hid, dropout, batch_first=True)
        self.ent_encoder_vis = nn.TransformerEncoder(ent_encoder_layer_vis, num_layer_enc_ent)
        ent_encoder_layer_txt = nn.TransformerEncoderLayer(dim_str, num_head, dim_hid, dropout, batch_first=True)
        self.ent_encoder_txt = nn.TransformerEncoder(ent_encoder_layer_txt, num_layer_enc_ent)

        rel_encoder_layer = nn.TransformerEncoderLayer(dim_str, num_head, dim_hid, dropout, batch_first=True)
        self.rel_encoder = nn.TransformerEncoder(rel_encoder_layer, num_layer_enc_rel)
        decoder_layer = nn.TransformerEncoderLayer(dim_str, num_head, dim_hid, dropout, batch_first=True)
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layer_dec)
        self.contrastive = ContrastiveLoss(temp=0.5)
        self.num_con = 256
        self.num_vis = ent_vis_mask.shape[1]
        if self.score_function == "tucker":
            self.tucker_decoder = TuckERLayer(dim_str, dim_str)
        else:
            pass

        torch.save(self.visual_token_embedding, open("visual_token.pth", "wb"))
        torch.save(self.text_token_embedding, open("textual_token.pth", "wb"))

        self.Mutan_MM_E = MutanLayer(256, 2)
        self.bceloss = nn.CrossEntropyLoss(label_smoothing=0.0)
        self.ent_attn = nn.Parameter(torch.zeros((dim_str,)))
        self.ent_attn.requires_grad_(True)
        self.init_weights()

        self.bn0 = torch.nn.BatchNorm2d(1)
        self.bn1 = torch.nn.BatchNorm2d(96)
        self.bn2 = torch.nn.BatchNorm1d(256)
        self.fc = torch.nn.Linear(49152, 256)
        self.inp_drop = torch.nn.Dropout(0.2)
        self.feature_map_drop = torch.nn.Dropout2d(0.2)
        self.hidden_drop = torch.nn.Dropout(0.3)
        self.register_parameter('b', Parameter(torch.zeros(self.num_ent)))

        self.b1_2d = nn.Conv2d(1, 32, kernel_size=1)
        self.b2_2d = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.b3_depth_2d = nn.Conv2d(1, 32, kernel_size=3, padding=1, groups=1)
        self.b3_point_2d = nn.Conv2d(32, 32, kernel_size=1)

        # self.b1_2d = nn.Conv2d(1, 32, kernel_size=3,padding=1)
        # self.b2_2d = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        # self.b3_depth_2d = nn.Conv2d(1, 32, kernel_size=7, padding=3, groups=1)
        # self.b3_point_2d = nn.Conv2d(32, 32, kernel_size=1)

        # self.b1_2d = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        # self.b2_2d = nn.Conv2d(1, 32, kernel_size=7, padding=3)
        # self.b3_depth_2d = nn.Conv2d(1, 32, kernel_size=9, padding=4, groups=1)
        # self.b3_point_2d = nn.Conv2d(32, 32, kernel_size=1)

        # self.b1_2d = nn.Conv2d(1, 32, kernel_size=7, padding=3)
        # self.b2_2d = nn.Conv2d(1, 32, kernel_size=9, padding=4)
        # self.b3_depth_2d = nn.Conv2d(1, 32, kernel_size=11, padding=5, groups=1)
        # self.b3_point_2d = nn.Conv2d(32, 32, kernel_size=1)

        # self.w1 = nn.Parameter(torch.tensor(0.8)).requires_grad_(True)
        # self.w2 = nn.Parameter(torch.tensor(0.1)).requires_grad_(True)
        # self.w3 = nn.Parameter(torch.tensor(0.1)).requires_grad_(True)

    def init_weights(self):
        nn.init.xavier_uniform_(self.ent_embeddings)
        nn.init.xavier_uniform_(self.rel_embeddings)
        nn.init.xavier_uniform_(self.proj_ent_vis.weight)
        nn.init.xavier_uniform_(self.proj_ent_txt.weight)
        nn.init.xavier_uniform_(self.ent_token)
        nn.init.xavier_uniform_(self.rel_token)
        nn.init.xavier_uniform_(self.lp_token)
        nn.init.xavier_uniform_(self.pos_str_ent)
        nn.init.xavier_uniform_(self.pos_vis_ent)
        nn.init.xavier_uniform_(self.pos_txt_ent)
        nn.init.xavier_uniform_(self.pos_str_rel)
        nn.init.xavier_uniform_(self.pos_vis_rel)
        nn.init.xavier_uniform_(self.pos_txt_rel)
        nn.init.xavier_uniform_(self.pos_head)
        nn.init.xavier_uniform_(self.pos_rel)
        nn.init.xavier_uniform_(self.pos_tail)

    def forward(self):
        ent = self.ent_token.expand(self.num_ent, -1, -1)
        ent_str = self.embdr(
            self.str_ent_ln(self.ent_embeddings)
        ) + self.pos_str_ent
        vis_tokens = self.visual_token_embedding(self.visual_token_index)
        vis_feat = self.visdr(
            self.vis_ln(self.proj_ent_vis(vis_tokens))
        ) + self.pos_vis_ent
        txt_tokens = self.text_token_embedding(self.text_token_index)
        txt_feat = self.txtdr(
            self.txt_ln(self.proj_ent_txt(txt_tokens))
        ) + self.pos_txt_ent
        vis_seq = torch.cat([ent_str, vis_feat], dim=1)
        txt_seq = torch.cat([ent_str, txt_feat], dim=1)
        ev = self.ent_encoder_vis(
            vis_seq, src_key_padding_mask=self.ent_mask_vis
        )[:, 0]
        et = self.ent_encoder_txt(
            txt_seq, src_key_padding_mask=self.ent_mask_txt
        )[:, 0]
        ent_emb = self.get_joint_embeddings(ev, et)
        rel_emb = self.embdr(
            self.str_rel_ln(self.rel_embeddings)
        ).squeeze(1)
        return (torch.cat([ent_emb, self.lp_token], dim=0),rel_emb,)


    def score(self, emb_ent, emb_rel, triplets):
        h_seq = emb_ent[triplets[:, 0] - self.num_rel].unsqueeze(dim=1) + self.pos_head
        r_seq = emb_rel[triplets[:, 1] - self.num_ent].unsqueeze(dim=1) + self.pos_rel
        t_seq = emb_ent[triplets[:, 2] - self.num_rel].unsqueeze(dim=1) + self.pos_tail
        output_dec = torch.cat([h_seq, r_seq, t_seq], dim=1)
        rel_emb = output_dec[:, 1, :]
        # rel_emb_conv = r_seq.view(-1, 1, 16, 16)#reqRel
        # condition_matrix = (triplets != self.num_ent + self.num_rel)
        # condition_matrix[:, 1] = False
        # ctx_emb_conv = output_dec[condition_matrix].view(-1, 1, 16, 16)
        ctx_emb = output_dec[triplets == self.num_ent + self.num_rel]
        if self.score_function == "tucker":
            tucker_emb = self.tucker_decoder(ctx_emb, rel_emb)
            score = torch.mm(tucker_emb, emb_ent[:-1].transpose(1, 0))
        else:
            score = torch.inner(ctx_emb, emb_ent[:-1])
        return score

    def loss_func(self, output, target):
        loss_s = self.bceloss(output[0], target)
        loss_i = self.bceloss(output[1], target)
        loss_d = self.bceloss(output[2], target)
        return self.w1*loss_s +  self.w2*loss_i +  self.w3*loss_d,loss_s,loss_i,loss_d

    def score_loss(self, score1, score2, score3, target):
        score = torch.softmax(score1, 1) + torch.softmax(score2, 1) + torch.softmax(score3, 1)
        loss = self.bceloss(score, target)
        return loss

    def get_joint_embeddings(self, ev, et):
        e = torch.stack((ev, et), dim=1)
        dot = torch.exp(e @ self.ent_attn)
        att_w = dot / torch.sum(dot, dim=1).reshape(-1, 1)
        w1, w2 = att_w[:, 0].reshape(-1, 1), att_w[:, 1].reshape(-1, 1)
        ej = w1 * ev + w2 * et
        return ej

    def score_conveTransformer(self, emb_ent, emb_rel, triplets):
        h_seq = emb_ent[triplets[:, 0] - self.num_rel].unsqueeze(dim=1) + self.pos_head
        r_seq = emb_rel[triplets[:, 1] - self.num_ent].unsqueeze(dim=1) + self.pos_rel
        t_seq = emb_ent[triplets[:, 2] - self.num_rel].unsqueeze(dim=1) + self.pos_tail
        dec_seq = torch.cat([h_seq, r_seq, t_seq], dim=1)
        rel_emb = dec_seq[:, 1, :].view(-1, 1, 16, 16)
        # rel_emb_conv = r_seq.view(-1, 1, 16, 16)#reqRel
        # condition_matrix = (triplets != self.num_ent + self.num_rel)
        # condition_matrix[:, 1] = False
        # ctx_emb_conv = output_dec[condition_matrix].view(-1, 1, 16, 16)
        ctx_emb = dec_seq[triplets == self.num_ent + self.num_rel].view(-1, 1, 16, 16)
        stacked_inputs = torch.cat([ctx_emb, rel_emb], 2)
        x = self.inp_drop(stacked_inputs)
        x = self.bn1(x)
        x = F.relu(x)
        score = torch.matmul(x, emb_ent[:-1].transpose(1, 0))
        score += self.b.expand_as(score)
        return score

    def contrastive_loss_finegrained(self, emb_ent1):
        ent_tkn_str = self.ent_token.tile(self.num_ent, 1, 1)
        ent_tkn_vis = self.ent_token.tile(self.num_ent, 1, 1)
        ent_tkn_txt = self.ent_token.tile(self.num_ent, 1, 1)
        rep_ent_str = self.embdr(self.str_ent_ln(self.ent_embeddings)) + self.pos_str_ent
        entity_visual_tokens = self.visual_token_embedding(self.visual_token_index)
        rep_ent_vis = self.visdr(self.vis_ln(self.proj_ent_vis(entity_visual_tokens))) + self.pos_vis_ent
        entity_text_tokens = self.text_token_embedding(self.text_token_index)
        rep_ent_txt = self.txtdr(self.txt_ln(self.proj_ent_txt(entity_text_tokens))) + self.pos_txt_ent
        ent_seq_vis = self.visGer(ent_tkn_vis, rep_ent_str, rep_ent_vis)
        ent_seq_txt = self.visTxt(ent_tkn_txt, rep_ent_str, rep_ent_txt)
        ent_embs_vis = self.trans_vis(ent_seq_vis, padding_mask=self.ent_mask_vis)
        ent_embs_txt = self.trans_txt(ent_seq_txt, padding_mask=self.ent_mask_txt)
        ent_embs = self.get_joint_embeddings(ent_embs_vis[:, 0], ent_embs_txt[:, 0])
        emb_ent2 = self.getENT(ent_embs, self.lp_token)
        ent_embs3 = torch.cat([ent_seq_vis[:,0], self.lp_token], dim=0)
        ent_embs4 = torch.cat([ent_seq_txt[:,0], self.lp_token], dim=0)
        ent_embs5 = torch.cat([torch.mean(torch.cat([ent_seq_vis, ent_seq_txt], dim=1), dim=1),self.lp_token],dim=0)
        select_ents = torch.randperm(emb_ent1.shape[0])[: self.num_con]
        contrastive_loss = 0
        similarities = []
        for emb in [emb_ent2, ent_embs3, ent_embs4, ent_embs5]:
            similarity = torch.nn.functional.cosine_similarity(emb_ent1[select_ents], emb[select_ents], dim=-1)
            similarities.append(similarity)
        attention_weights = torch.softmax(torch.stack(similarities, dim=0), dim=0)
        for i, emb in enumerate([emb_ent2, ent_embs3, ent_embs4, ent_embs5]):
            loss = self.contrastive(emb_ent1[select_ents], emb[select_ents])
            contrastive_loss += attention_weights[i] * loss
        return contrastive_loss.sum()
    def tucker(self, emb_ent, emb_rel, triplets):
        h_seq = emb_ent[triplets[:, 0] - self.num_rel].unsqueeze(dim=1) + self.pos_head
        r_seq = emb_rel[triplets[:, 1] - self.num_ent].unsqueeze(dim=1) + self.pos_rel
        t_seq = emb_ent[triplets[:, 2] - self.num_rel].unsqueeze(dim=1) + self.pos_tail
        dec_seq = torch.cat([h_seq, r_seq, t_seq], dim=1)
        rel_emb = dec_seq[:, 1, :]
        ctx_emb = dec_seq[triplets == self.num_ent + self.num_rel]
        tucker_emb = self.tucker_decoder(ctx_emb, rel_emb)
        score = torch.mm(tucker_emb, emb_ent[:-1].transpose(1, 0))
        return score

    def pos_neg_logits2(self, score, label):
        logits = torch.softmax(score, dim=-1)
        pos_logits = logits.gather(1, label.unsqueeze(1)).squeeze(1)
        masked_score = score.clone()
        masked_score.scatter_(1, label.unsqueeze(1).long(), -float('inf'))
        valid_mask = (masked_score != -float('inf')).float()
        uniform_probs = valid_mask / (valid_mask.sum(dim=1, keepdim=True) + 1e-8)
        neg_idx = torch.multinomial(uniform_probs, 1).squeeze(1)
        batch_idx = torch.arange(score.size(0)).cuda()
        neg_logits = logits[batch_idx, neg_idx]
        return pos_logits, neg_logits

    def pos_neg_logits_vectorized(self, score, label, labels):
        logits = torch.softmax(score, dim=-1)
        pos_logits = logits.gather(1, label.unsqueeze(1)).squeeze(1)
        batch_size, num_entities = score.shape
        device = score.device
        valid_mask = (labels != -1)
        valid_labels = labels[valid_mask]

        if len(valid_labels) > 0:
            row_counts = valid_mask.sum(dim=1)
            rows = torch.repeat_interleave(
                torch.arange(batch_size, device=device),
                row_counts
            )
            masked_score = score.clone()
            masked_score[rows, valid_labels] = -float('inf')
        else:
            masked_score = score.clone()
            masked_score.scatter_(1, labels.unsqueeze(1).long(), -float('inf'))

        batch_idx = torch.arange(batch_size, device=device)
        neg_idx = masked_score.argmax(dim=1)
        neg_logits = logits[batch_idx, neg_idx]

        return pos_logits, neg_logits

class ConvM(nn.Module):
    def __init__(self):
        super(ConvM, self).__init__()

        self.conv1_spatial = nn.Conv2d(2, 1, 3, stride=1, padding=1, groups=1)
        self.conv2_spatial = nn.Conv2d(1, 1, 3, stride=1, padding=1, groups=1)

        self.avg1 = nn.Conv2d(32, 16, 1, stride=1, padding=0)
        self.avg2 = nn.Conv2d(32, 16, 1, stride=1, padding=0)
        self.max1 = nn.Conv2d(32, 16, 1, stride=1, padding=0)
        self.max2 = nn.Conv2d(32, 16, 1, stride=1, padding=0)

        self.avg11 = nn.Conv2d(16, 32, 1, stride=1, padding=0)
        self.avg22 = nn.Conv2d(16, 32, 1, stride=1, padding=0)
        self.max11 = nn.Conv2d(16, 32, 1, stride=1, padding=0)
        self.max22 = nn.Conv2d(16, 32, 1, stride=1, padding=0)

    def forward(self, f1, f2):
        b, c, h, w = f1.size()

        f1 = f1.reshape([b, c, -1])
        f2 = f2.reshape([b, c, -1])

        avg_1 = torch.mean(f1, dim=-1, keepdim=True).unsqueeze(-1)
        max_1, _ = torch.max(f1, dim=-1, keepdim=True)
        max_1 = max_1.unsqueeze(-1)

        avg_1 = F.relu(self.avg1(avg_1))
        max_1 = F.relu(self.max1(max_1))
        avg_1 = self.avg11(avg_1).squeeze(-1)
        max_1 = self.max11(max_1).squeeze(-1)
        a1 = avg_1 + max_1

        avg_2 = torch.mean(f2, dim=-1, keepdim=True).unsqueeze(-1)
        max_2, _ = torch.max(f2, dim=-1, keepdim=True)
        max_2 = max_2.unsqueeze(-1)

        avg_2 = F.relu(self.avg2(avg_2))
        max_2 = F.relu(self.max2(max_2))
        avg_2 = self.avg22(avg_2).squeeze(-1)
        max_2 = self.max22(max_2).squeeze(-1)
        a2 = avg_2 + max_2

        cross = torch.matmul(a1, a2.transpose(1, 2))

        a1 = torch.matmul(F.softmax(cross, dim=-1), f1)
        a2 = torch.matmul(F.softmax(cross.transpose(1, 2), dim=-1), f2)

        a1 = a1.reshape([b, c, h, w])
        avg_out = torch.mean(a1, dim=1, keepdim=True)
        max_out, _ = torch.max(a1, dim=1, keepdim=True)
        a1 = torch.cat([avg_out, max_out], dim=1)
        a1 = F.relu(self.conv1_spatial(a1))
        a1 = self.conv2_spatial(a1)
        a1 = a1.reshape([b, 1, -1])
        a1 = F.softmax(a1, dim=-1)

        a2 = a2.reshape([b, c, h, w])
        avg_out = torch.mean(a2, dim=1, keepdim=True)
        max_out, _ = torch.max(a2, dim=1, keepdim=True)
        a2 = torch.cat([avg_out, max_out], dim=1)
        a2 = F.relu(self.conv1_spatial(a2))
        a2 = self.conv2_spatial(a2)
        a2 = a2.reshape([b, 1, -1])
        a2 = F.softmax(a2, dim=-1)

        f1 = f1 * a1 + f1
        f2 = f2 * a2 + f2

        f1 = f1.squeeze(0)
        f2 = f2.squeeze(0)

        return f1.transpose(0, 1), f2.transpose(0, 1)

class ConvTransE(torch.nn.Module):
    def __init__(self, num_entities, embedding_dim, dropout=0, channels=50, kernel_size=3):
        super(ConvTransE, self).__init__()

        self.dropout1 = torch.nn.Dropout(dropout)
        self.dropout2 = torch.nn.Dropout(dropout)
        self.dropout3 = torch.nn.Dropout(dropout)
        self.embedding_dim = embedding_dim

        self.conv = torch.nn.Conv1d(2, channels, kernel_size,
                                    stride=1, padding=int(math.floor(kernel_size / 2)))
        self.bn0 = torch.nn.BatchNorm1d(2)
        self.bn1 = torch.nn.BatchNorm1d(channels)
        self.bn2 = torch.nn.BatchNorm1d(embedding_dim)

        self.fc1 = torch.nn.Linear(embedding_dim * channels, embedding_dim)

    def forward(self, embedding, emb_rel, triplets):
        batch_size = len(triplets)
        e1_embedded_all = torch.tanh(embedding)
        e1_embedded = e1_embedded_all[triplets[:, 0]].unsqueeze(1)
        rel_embedded = emb_rel[triplets[:, 1]].unsqueeze(1)

        stacked_inputs = torch.cat([e1_embedded, rel_embedded], 1)
        stacked_inputs = self.bn0(stacked_inputs)
        x = self.dropout1(stacked_inputs)
        x = self.conv(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = x.view(batch_size, -1)
        x = self.fc1(x)
        x = self.dropout3(x)
        if batch_size > 1:
            x = self.bn2(x)
        x = F.relu(x)
        x = torch.mm(x, e1_embedded_all.transpose(1, 0))

        return x

    def ma(self,ent_embs,rel_embs,batch):
        x=ConvTransE(ent_embs,rel_embs,batch)
        return x
