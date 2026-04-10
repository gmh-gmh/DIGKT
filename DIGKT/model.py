DEBUG_NAN = True 
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange 
from MALA import MALA1DAdapter, MALAAttention
from SLA import SimplifiedLinearAttention
class Gate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, dim)
 
    def forward(self, x):
        gate = torch.sigmoid(self.fc(self.norm(x)))
        return x * gate
class ReKT(nn.Module):
    def __init__(self, pro_max, skill_max, d, p, heads, dout):
        super(ReKT, self).__init__()
        self.pro_max = pro_max
        self.skill_max = skill_max
        self.pro_embed = nn.Parameter(torch.rand(pro_max, d))
        self.skill_embed = nn.Parameter(torch.rand(skill_max, d))

        self.ans_embed = nn.Parameter(torch.rand(2, d))

        self.out = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.ReLU(),
            nn.Dropout(p=p),
            nn.Linear(d, 1)
        )
        self.out_1 = nn.Sequential(
            nn.Linear( d, d),
            nn.ReLU(),
            nn.Dropout(p=p),
            nn.Linear(d, 1)
        )
        self.out_2 = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.ReLU(),
            nn.Dropout(p=p),
            nn.Linear(d, 1)
        )
        self.dropout = nn.Dropout(p=p)

        self.time_embed = nn.Parameter(torch.rand(200, d))

        self.ls_state = nn.Parameter(torch.rand(1, d))
        self.c_state = nn.Parameter(torch.rand(1, d))

        self.pro_state = nn.Parameter(torch.rand(199, d))
        self.skill_state = nn.Parameter(torch.rand(199, d))
        
        encoder_layer = nn.TransformerEncoderLayer(d_model= d, nhead=4)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.lstm = nn.LSTM(input_size=2 * d, hidden_size=d, num_layers=1, batch_first=True)
        self.lstm_1 = nn.LSTM(input_size=d, hidden_size=d, num_layers=1, batch_first=True)
        self.lstm_2 = nn.LSTM(input_size=3 * d, hidden_size=d, num_layers=1, batch_first=True)

        self.linear = nn.Linear(in_features=2 * d, out_features=d)
        self.linear_1 = nn.Linear(in_features=d, out_features=d)
        self.linear_2 = nn.Linear(in_features=3 * d, out_features=d)
        self.linear_3 = nn.Linear(in_features=d, out_features=pro_max)
        self.linear_4 = nn.Linear(in_features=199, out_features=d)

        self.fcn = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.Sigmoid()
        )

        self.fcn_1 = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.Sigmoid()
        )
        
        
        self.W1_l = nn.Parameter(torch.randn(3 * d,  d))  
        self.W2_l = nn.Parameter(torch.randn( d, d))    

        self.b1_l = nn.Parameter(torch.zeros(d))  
        self.b2_l = nn.Parameter(torch.zeros(d))    
        
        
        self.mlp1 = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, d)
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, d)
        )
        self.mlp3 = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, d)
        )
        self.gate1 = Gate(d)
        self.gate2 = Gate(d)
        self.gate3 = Gate(d)
        
        
        self.w_l = nn.Parameter(torch.randn(d, d))
        self.b_l = nn.Parameter(torch.zeros(d))
        
        self.w_c = nn.Parameter(torch.randn(d, d))
        self.b_c = nn.Parameter(torch.zeros(d))
        
        self.w_o = nn.Parameter(torch.randn( d, 2 * d))
        self.b_o = nn.Parameter(torch.zeros( d))
        
        self.w_q = nn.Parameter(torch.randn( d, 2 * d))
        self.b_q = nn.Parameter(torch.zeros(d))
        
        self.w_b = nn.Parameter(torch.randn( d, 4 * d))
        self.b_b = nn.Parameter(torch.zeros(d))
        
        self.w_1 = nn.Parameter(torch.randn( d, 4 * d))
        self.b_1 = nn.Parameter(torch.zeros(d))

        self.encoderNextSkill = nn.Embedding(num_embeddings=pro_max + 1, embedding_dim=d, padding_idx=0)
        self.encoderNextQues = nn.Embedding(num_embeddings=pro_max + 1, embedding_dim=d, padding_idx=0)
        self.sigmoid = nn.Sigmoid()
        self.transL = nn.Linear(4 * d, d)
        self.transDiff = nn.Linear(d, d)
        self.transAlpha = nn.Linear(d, d)
        self.transK = nn.Linear(2 * d, d)
        self.transG = nn.Linear(4 * d, d)
        self.transS = nn.Linear(4 * d, d)

        self.x_onehot = torch.eye(d)
        
        self.lambda_ = nn.Parameter(torch.tensor(0.1))

        self.attn = nn.MultiheadAttention(embed_dim=d, num_heads=heads, dropout=dout)
        self.ffn = nn.ModuleList([nn.Linear(in_features=d, out_features=d, bias=True) for _ in range(2)])

        self.layer_norm1 = nn.LayerNorm(d)
        self.layer_norm2 = nn.LayerNorm(d)

        self.akt_pro_diff = nn.Parameter(torch.rand(pro_max, 1))
        self.akt_pro_change = nn.Parameter(torch.rand(skill_max, d))
        
        
        self.obtain_pro_state = nn.Sequential(
            nn.Linear(2 * d, d)
        )

        self.global_attn = SimplifiedLinearAttention(
            dim = d,               
            window_size = (1,1),
            num_heads = 8,  
            qkv_bias = True,      
            qk_scale = None,       
            attn_drop = 0.4,        
            proj_drop = 0.4,       
            focusing_factor = 3,    
            #focusing_factor = 6,
            #kernel_size = 3        
            kernel_size = 5   
        )

        self.obtain_pro_forget = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.Sigmoid()
        )
        self.mala_pro = MALA1DAdapter(dim=d, num_heads=8)
        self.pro_proj = nn.Linear(2*d, d)
        
        self.obtain_skill_state = nn.Sequential(
            nn.Linear(2 * d, d)
        )
        self.obtain_all_state = nn.Sequential(
            nn.Linear(2 * d, d)
        )
        
        self.obtain_all_forget = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.Sigmoid()
        )
    

    def forward(self, last_problem, last_skill, last_ans, next_problem, next_skill, next_ans):
        device = last_problem.device
        batch = last_problem.shape[0]
        seq = last_problem.shape[-1]

       
        next_pro_embed = F.embedding(next_problem, self.pro_embed) + F.embedding(next_skill,
                                                                                 self.skill_embed) + F.embedding(
            next_problem, self.akt_pro_diff) * F.embedding(next_skill, self.akt_pro_change)
        next_X = next_pro_embed + F.embedding(next_ans.long(), self.ans_embed)
        ans = F.embedding(last_ans.long(), self.ans_embed)
        
        last_pro_time = torch.zeros((batch, self.pro_max)).to(device)
        last_skill_time = torch.zeros((batch, self.skill_max)).to(device)

        pro_state = self.pro_state.unsqueeze(0).repeat(batch, 1, 1)
        skill_state = self.skill_state.unsqueeze(0).repeat(batch, 1, 1)

        last_pro_state = self.pro_state.unsqueeze(0).repeat(batch, 1, 1)  # batch seq d
        last_skill_state = self.skill_state.unsqueeze(0).repeat(batch, 1, 1)  # batch seq d

        batch_index = torch.arange(batch).to(device)

        all_state = self.ls_state.repeat(batch, 1)
        all_time_gap = torch.ones((batch, seq)).to(device)
        all_time_gap_embed = F.embedding(all_time_gap.long(), self.time_embed)
 
        last_state = None
        res_p = []

        attn_inputs = []

        last_pro_embed = F.embedding(last_problem, self.pro_embed) + F.embedding(last_skill,
                                                                                 self.skill_embed) + F.embedding(
            last_problem, self.akt_pro_diff) * F.embedding(last_skill, self.akt_pro_change)


        for now_step in range(seq):

            now_pro_embed = next_pro_embed[:, now_step]
            now_item_pro = next_problem[:, now_step]
            now_item_skill = next_skill[:, now_step]
            now_item_ans = next_ans[:, now_step]

            last_batch_pro_time = last_pro_time[torch.arange(batch), now_item_pro]
            last_batch_pro_state = pro_state[torch.arange(batch), last_batch_pro_time.long()]

            time_gap = now_step - last_batch_pro_time
            time_gap_embed = F.embedding(time_gap.long(), self.time_embed)

            last_batch_skill_time = last_skill_time[torch.arange(batch), now_item_skill]
            last_batch_skill_state = skill_state[torch.arange(batch), last_batch_skill_time.long()]

            skill_time_gap = now_step - last_batch_skill_time
            skill_time_gap_embed = F.embedding(skill_time_gap.long(), self.time_embed)
 
            lbps=last_batch_pro_state
            item_pro_state_lstm = self.transformer_encoder(
                self.dropout(self.linear(torch.cat([last_batch_pro_state.unsqueeze(1), time_gap_embed.unsqueeze(1)], dim=-1))))
            last_batch_pro_state1 = last_batch_pro_state * torch.sigmoid(item_pro_state_lstm.squeeze(1))

            pro_input = torch.cat([lbps.unsqueeze(1), time_gap_embed.unsqueeze(1)], dim=-1)
            pro_input_proj = self.pro_proj(pro_input)  # (B, 1, d) 
            pro_updated = self.mala_pro(pro_input_proj)  # (B, 1, d)
            last_batch_pro_state2 = lbps * torch.sigmoid(pro_updated.squeeze(1))
 
            last_batch_pro_state=last_batch_pro_state1*0.6+last_batch_pro_state2*0.4

            now_skill_state = last_batch_skill_state  # batch d 
            
            item_skill_state_lstm = self.transformer_encoder(
                self.dropout(self.linear(torch.cat([last_batch_skill_state.unsqueeze(1), skill_time_gap_embed.unsqueeze(1)], dim=-1))))
            last_batch_skill_state1 = last_batch_skill_state * torch.sigmoid(item_skill_state_lstm.squeeze(1))

            item_skill_state_lstm2, last_state = self.lstm(
                self.dropout(
                    torch.cat([now_skill_state.unsqueeze(1), skill_time_gap_embed.unsqueeze(1)], dim=-1)),
                last_state)
            last_batch_skill_state2 = now_skill_state * torch.sigmoid(item_skill_state_lstm2.squeeze(1))
           
            last_batch_skill_state=last_batch_skill_state1/2+last_batch_skill_state2/2

            item_all_state_lstm = self.transformer_encoder(
                self.dropout(self.linear_2(torch.cat([all_state.unsqueeze(1), all_time_gap_embed[:, now_step].unsqueeze(1), now_pro_embed.unsqueeze(1)],dim=-1))))
            last_batch_all_state1 = all_state * torch.sigmoid(item_all_state_lstm.squeeze(1))
            
            
            item_all_state_forget = self.obtain_all_forget(
                self.dropout(torch.cat([all_state, all_time_gap_embed[:, now_step]], dim=-1)))
            last_batch_all_state2 = all_state * item_all_state_forget
            
            
            last_batch_all_state=last_batch_all_state1*0.5+last_batch_all_state2*0.5 
            
            final_state_1 = torch.cat([last_batch_all_state, last_batch_pro_state, last_batch_skill_state],dim=-1)
            final_state = self.out(self.dropout(final_state_1)) 

            q = now_pro_embed - final_state

            input_gates = torch.sigmoid(torch.matmul(q, self.w_l.t()) + self.b_l)
            c_title = torch.tanh(torch.matmul(q, self.w_c.t()) + self.b_c)
            c_title = F.dropout(c_title, p=0.4, training=self.training)

            ccc = input_gates * c_title
            ans = ans.to("cuda")
            ans_1 = ans.mean(dim=1)

            x = torch.cat([ccc, ans_1], dim=-1)
            xx = torch.sigmoid(torch.matmul(x, self.w_o.t()) + self.b_o)
            xx_title = torch.tanh(torch.matmul(x, self.w_q.t()) + self.b_q)

            xx = xx * xx_title 

         
            ins = torch.cat([last_batch_all_state, last_batch_pro_state, last_batch_skill_state,now_pro_embed], dim=-1)
            ooo = torch.sigmoid(torch.matmul(ins, self.w_1.t()) + self.b_1)

            kkk = ooo * now_pro_embed + (1 - ooo) * xx
            
            embNextSkill = self.encoderNextSkill(now_item_skill)       
            embNextQues = self.encoderNextQues(now_item_pro)           
            difficultyNextSkill = self.sigmoid(embNextQues)            
            nextInput = embNextSkill * (1 + difficultyNextSkill)     
            nextFullInfo = torch.cat([last_batch_all_state, last_batch_pro_state, last_batch_skill_state, now_pro_embed], dim=-1) 

            L_c = self.sigmoid(self.transL(nextFullInfo))             
            Diff = self.sigmoid(self.transDiff(now_pro_embed))          
            q_alpha = self.sigmoid(self.transAlpha(now_pro_embed))      
            G = self.sigmoid(self.transG(nextFullInfo))                
            S = self.sigmoid(self.transS(nextFullInfo))                
            x = 4 * q_alpha * (L_c -  Diff)
       
            L = torch.sigmoid(x)  
            c1 = L * (1 - S)
            c2 = (1 - L) * G
            predictAllSkill = c1 + c2
            final_state_2 = torch.cat([kkk, predictAllSkill, now_pro_embed],dim=-1)            
            P = torch.sigmoid(self.out(self.dropout(final_state_2))).squeeze(-1)
            last_pro_state[:, now_step] = last_batch_pro_state
            last_skill_state[:, now_step] = last_batch_skill_state
            res_p.append(P)

            pro_get = next_X[:, now_step]
            skill_get = next_X[:, now_step]

            decay_factor = torch.exp(-self.lambda_ * skill_time_gap_embed)  # shape: (batch, dim)
            lbss=last_batch_skill_state
            last_batch_skill_state = last_batch_skill_state * decay_factor
            k_skill = self.dropout(torch.cat([last_batch_skill_state.unsqueeze(1), skill_get.unsqueeze(1)], dim=-1))
            q_skill = self.dropout(torch.cat([last_batch_skill_state.unsqueeze(1), skill_get.unsqueeze(1)], dim=-1)) 
            v_skill = self.dropout(torch.cat([last_batch_skill_state.unsqueeze(1), skill_get.unsqueeze(1)], dim=-1))
            value_skill_in = self.linear(v_skill).permute(1, 0, 2)
            key_skill_in = self.linear(k_skill).permute(1, 0, 2)
            query_skill_in = self.linear(q_skill).permute(1, 0, 2)
 
            attn_mask = torch.triu(torch.ones((seq, seq), device=device) == 1).transpose(0, 1)
            attn_mask = attn_mask.unsqueeze(0).expand(batch * self.attn.num_heads, -1, -1)
            atn_out_skill, _ = self.attn(query_skill_in, key_skill_in, value_skill_in, attn_mask=None)
            atn_out_skill = value_skill_in + atn_out_skill
            atn_out_skill = self.layer_norm1(atn_out_skill)
            atn_out_skill = atn_out_skill.permute(1, 0, 2)
            ffn_out_skill = self.dropout(self.ffn[1](F.relu(self.ffn[0](atn_out_skill))))
            ffn_out_skill = self.layer_norm2(ffn_out_skill + atn_out_skill)
            last_batch_skill_state1 = last_batch_skill_state + torch.tanh(ffn_out_skill.squeeze(1))   
            item_skill_obtain = self.obtain_skill_state(
                self.dropout(torch.cat([lbss, skill_get], dim=-1)))
            last_batch_skill_state2 = lbss + torch.tanh(item_skill_obtain)
            last_batch_skill_state=last_batch_skill_state1/2+last_batch_skill_state2/2

            decay_factor = torch.exp(-self.lambda_ * time_gap_embed)  # shape: (batch, dim)  
            last_batch_pro_state = last_batch_pro_state * decay_factor
            lbps=last_batch_pro_state 
            pro_input2 = torch.cat([last_batch_pro_state.unsqueeze(1), pro_get.unsqueeze(1)], dim=-1)
            pro_input_proj = self.pro_proj(pro_input2)  # (B, 1, d) 
            pro_updated = self.global_attn(pro_input_proj)  # (B, 1, d)
            last_batch_pro_state1 = last_batch_pro_state * torch.sigmoid(pro_updated.squeeze(1))
            item_pro_obtain = self.obtain_pro_state(
                self.dropout(torch.cat([lbps, pro_get], dim=-1)))
            last_batch_pro_state2 = lbps + torch.tanh(item_pro_obtain)
            last_batch_pro_state=last_batch_pro_state1/2+last_batch_pro_state2/2
            lbas=last_batch_all_state
            decay_factor = torch.exp(-self.lambda_ * all_time_gap_embed[:, now_step])  # shape: (batch, dim)
            last_batch_all_state = last_batch_all_state * decay_factor
            k_all = self.dropout(
                torch.cat([last_batch_all_state.unsqueeze(1), next_X[:, now_step].unsqueeze(1)], dim=-1))
            q_all = self.dropout(
                torch.cat([last_batch_all_state.unsqueeze(1), next_X[:, now_step].unsqueeze(1)], dim=-1))
            v_all = self.dropout(
                torch.cat([last_batch_all_state.unsqueeze(1), next_X[:, now_step].unsqueeze(1)], dim=-1))
            value_all_in = self.linear(v_all).permute(1, 0, 2)
            key_all_in = self.linear(k_all).permute(1, 0, 2)
            query_all_in = self.linear(q_all).permute(1, 0, 2)
            attn_mask = torch.triu(torch.ones((seq, seq), device=device) == 1).transpose(0, 1)
            attn_mask = attn_mask.unsqueeze(0).expand(batch * self.attn.num_heads, -1, -1)
            atn_out_all, _ = self.attn(query_all_in, key_all_in, value_all_in, attn_mask=None)
            atn_out_all = value_all_in + atn_out_all
            atn_out_all = self.layer_norm1(atn_out_all)
            atn_out_all = atn_out_all.permute(1, 0, 2)
            ffn_out_all = self.dropout(self.ffn[1](F.relu(self.ffn[0](atn_out_all))))
            ffn_out_all = self.layer_norm2(ffn_out_all + atn_out_all)
            last_batch_all_state1 = last_batch_all_state + torch.tanh(ffn_out_all.squeeze(1))
            item_all_obtain = self.obtain_all_state(
                self.dropout(torch.cat([lbas, next_X[:, now_step]], dim=-1)))
            last_batch_all_state2 = lbas + torch.tanh(item_all_obtain)#״̬����ģ�� Zt = Responset + T anh([Responset �� Xt]W2 + b2)
            last_batch_all_state=last_batch_all_state1/2+last_batch_all_state2/2
            all_state = last_batch_all_state 
            last_pro_state[:, now_step] = last_batch_pro_state
            last_skill_state[:, now_step] = last_batch_skill_state
            last_pro_time[batch_index, now_item_pro] = now_step
            pro_state[:, now_step] = last_batch_pro_state
            last_skill_time[batch_index, now_item_skill] = now_step
            skill_state[:, now_step] = last_batch_skill_state
        res_p = torch.stack(res_p, dim=1)
        return res_p