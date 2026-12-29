# -*- coding: utf-8 -*-
"""
Created on Fri May 20 20:08:59 2022

@author: LSH
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Three different activation function uses in the ZINB-based denoising autoencoder.
MeanAct = lambda x: torch.clamp(torch.exp(x), 1e-5, 1e4)
DispAct = lambda x: torch.clamp(F.softplus(x), 1e-4, 1e3)
PiAct = lambda x: 1/(1+torch.exp(-1 * x))

# A general GCN layer.
class GNNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GNNLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adj, active=True):
        support = torch.mm(features, self.weight)
        output = torch.mm(adj, support)
        if active:
            output = torch.tanh(output)
        return output


class GNNLayer0(nn.Module):
    def __init__(self, in_features, out_features):
        super(GNNLayer0, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adj, active=True):
        # 计算支持矩阵
        support = torch.mm(features, self.weight)
        # support(1350,64)
        # 计算输出特征
        output = torch.mm(adj, support)
        # output(1350,64)
        # 如果激活函数被启用，应用tanh激活函数
        if active:
            output = torch.tanh(output)
            # output(1350,64)
        # 添加残差连接
        output = output + features  # feature(1350,256)
        return output


# A dot product operation uses in the decoder of GAE. 
def dot_product_decode(Z):
	A_pred = torch.sigmoid(torch.matmul(Z,Z.t()))
	return A_pred

# A random Gaussian noise uses in the ZINB-based denoising autoencoder.
class GaussianNoise(nn.Module):
    def __init__(self, device, sigma=1, is_relative_detach=True):
        super(GaussianNoise,self).__init__()
        self.sigma = sigma
        self.is_relative_detach = is_relative_detach
        self.noise = torch.tensor(0, device = device)

    def forward(self, x):
        if self.training and self.sigma != 0:
            scale = self.sigma * x.detach() if self.is_relative_detach else self.sigma * x
            sampled_noise = self.noise.repeat(*x.size()).float().normal_() * scale
            x = x + sampled_noise
        return x 

# A multi-head attention layer has two different input (query and key/value).
class AttentionWide(nn.Module):
    def __init__(self, emb, p = 0.2, heads=8, mask=False):
        super().__init__()

        self.emb = emb
        self.heads = heads
        # self.mask = mask
        self.dropout = nn.Dropout(p)
        self.tokeys = nn.Linear(emb, emb * heads, bias=False)
        self.toqueries = nn.Linear(emb, emb * heads, bias=False)
        self.tovalues = nn.Linear(emb, emb * heads, bias=False)

        self.unifyheads = nn.Linear(heads * emb, emb)

    def forward(self, x, y):
        b = 1
        t, e = x.size()
        h = self.heads
        # assert e == self.emb, f'Input embedding dimension {{e}} should match layer embedding dim {{self.emb}}'

        keys = self.tokeys(x).view(b, t, h, e)
        queries = self.dropout(self.toqueries(y)).view(b, t, h, e)
        values = self.tovalues(x).view(b, t, h, e)

        # dot-product attention

        # folding heads to batch dimensions
        keys = keys.transpose(1, 2).contiguous().view(b * h, t, e)
        queries = queries.transpose(1, 2).contiguous().view(b * h, t, e)
        values = values.transpose(1, 2).contiguous().view(b * h, t, e)

        queries = queries / (e ** (1 / 4))
        keys = keys / (e ** (1 / 4))

        dot = torch.bmm(queries, keys.transpose(1, 2))

        assert dot.size() == (b * h, t, t)

        # if self.mask:
        #     mask_(dot, maskval=float('-inf'), mask_diagonal=False)

        # row wise self attention probabilities
        dot = F.softmax(dot, dim=2)
        self.attention_weights = dot
        out = torch.bmm(dot, values).view(b, h, t, e)
        out = out.transpose(1, 2).contiguous().view(b, t, h * e)

        return self.unifyheads(out)

class AttentionLayer(nn.Module):
    def __init__(self,input_dim=64,output_dim=64,alpha=0.2,bias=True):
        super(AttentionLayer, self).__init__()

        self.input_dim = input_dim   # 输入维度
        self.output_dim = output_dim  # 输出维度
        self.alpha = alpha  # 超参数，用于leakyrelu的负斜率

        self.weight = nn.Parameter(torch.randn(input_dim, output_dim))
        self.weight_interact = nn.Parameter(torch.randn(self.input_dim, self.output_dim))
        self.a = nn.Parameter(torch.zeros(size=(2 * self.output_dim, 1)))

        # 若需要bias，则创建一个可学习的偏置参数
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(self.output_dim))
        else:
            self.register_parameter('bias', None)
        # 调用reset_parameters方法初始化权重和偏置
        self.reset_parameters()


    def reset_parameters(self):
        # 初始化权重和偏置参数的方法
        nn.init.xavier_uniform_(self.weight.data, gain=1.414)
        nn.init.xavier_uniform_(self.weight_interact.data, gain=1.414)
        if self.bias is not None:
            self.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def _prepare_attentional_mechanism_input(self, x):
        # 准备注意力机制的输入
        Wh1 = torch.matmul(x, self.a[:self.output_dim, :])
        Wh2 = torch.matmul(x, self.a[self.output_dim:, :])
        e = F.leaky_relu(Wh1 + Wh2.T, negative_slope=self.alpha)
        return e


    def forward(self, x, adj):
        h = torch.matmul(x, self.weight)
        # 将输入特征与权重相乘得到新的特征表示h
        e = self._prepare_attentional_mechanism_input(h)
        # 计算得到注意力分数

        zero_vec = -9e15 * torch.ones_like(e)
        # 创建一个与e同形状的零向量，用于将非连接的注意力分数设置为负无穷
        attention = torch.where(adj.to_dense() > 0, e, zero_vec)
        # 根据邻接矩阵，将e中对应不存在的连接设置为负无穷
        attention = F.softmax(attention, dim=1)
        # 对注意力分数进行归一化
        # attention = F.softmax(e, dim=1)

        attention = F.dropout(attention, training=self.training)
        # 应用dropout，防止过拟合
        h_pass = torch.matmul(attention, h)
        # 根据注意力分数对特征h进行加权求和

        output_data = h_pass
        # 将加权求和后的特征作为输出数据

        output_data = F.leaky_relu(output_data, negative_slope=self.alpha)
        # 使用leakyrelu激活函数处理输出数据
        output_data = F.normalize(output_data, p=2, dim=1)
        # 对输出数据进行L2归一化

        if self.bias is not None:
            output_data = output_data + self.bias.view(1, -1)
        #  若有偏置，将其加到输出数据上

        return output_data


# Final model
class AttentionAE(nn.Module):
    def __init__(self, n_enc_1, n_enc_2, n_dec_1, n_dec_2,
                 n_input, n_z, heads, device):
        super(AttentionAE, self).__init__()

        # autoencoder for intra information
        #self.dropout = nn.Dropout(0.2)
        self.Gnoise = GaussianNoise(sigma=0.1, device=device)
        self.enc_1 = nn.Linear(n_input, n_enc_1)  # 编码-第一层全连接层
        self.BN_1 = nn.BatchNorm1d(n_enc_1)  # 第一层的批量归一层，可以减小过拟合的风险，使模型更具有普适性
        self.enc_2 = nn.Linear(n_enc_1, n_enc_2)  # 编码-第二层全连接层
        self.BN_2 = nn.BatchNorm1d(n_enc_2)     # 第二层的批量归一层
        self.z_layer = nn.Linear(n_enc_2, n_z)    # 嵌入向量生成层
        
        self.dec_1 = nn.Linear(n_z, n_dec_1)   # 解码-第一层
        self.dec_2 = nn.Linear(n_dec_1, n_dec_2)  # 解码-第二层
   
        self.calcu_pi = nn.Linear(n_dec_2, n_input)  # 位置编码层，以计算位置编码
        self.calcu_disp = nn.Linear(n_dec_2, n_input)  # 位置变换层，以计算位置变换
        self.calcu_mean = nn.Linear(n_dec_2, n_input)  # 均值计算层，计算均值
       
        self.gnn_1 = GNNLayer(n_enc_1, n_enc_2)   # 第一层GNN，即图神经网络层，学习低维表示中的图结构信息
        # n_enc_1(256) n_enc_2(64)
        self.gnn_2 = GNNLayer0(n_enc_2, n_z)     # 第二层GNN
        #  n_enc_2(64) n_z(64)

        self.attn1 = AttentionWide(n_enc_2,heads=heads)  # 第一层attention机制，对输入数据的不同部分进行加权融合，以突出重要信息
        self.attn2 = AttentionWide(n_z,heads=heads)    # 第二层attention机制

        # self.attn1 = AttentionLayer(n_enc_2,output_dim=64)  # 第一层attention机制，对输入数据的不同部分进行加权融合，以突出重要信息
        # self.attn2 = AttentionLayer(n_z,output_dim=64)


    def forward(self, x, adj):
        # x(1350,2000) adj(1350,1350)(cell,cell)
        # 在输入数据x添加高斯噪声，通过第一层的全连接层和BatchNorm层，计算第一层的输出
        enc_h1 = self.BN_1(F.relu(self.enc_1(self.Gnoise(x))))
        # enc_h1(1350,256)
        # enc_h1 = (self.attn1(enc_h1, h1)).squeeze(0) + enc_h1
        h1 = self.gnn_1(enc_h1, adj)  # 计算第一个GNN层的输出
        # h1(1350,64)
        h2 = self.gnn_2(h1, adj)       # 计算第二个GNN层的输出
        #  h2(1350,64)
        # 在第一层的输出上添加高斯噪声，通过第二层的全连接层和BatchNorm层，计算第二层的输出
        enc_h2 = self.BN_2(F.relu(self.enc_2(self.Gnoise(enc_h1))))
        # enc_h2(1350,64)
        # 第二层的输出和第一个GNN层的输出 放到第一层的attention机制中，计算加权融合后的输出，去掉多余的维度
        enc_h2 = (self.attn1(enc_h2, h1)).squeeze(0)+enc_h2
        # 在第二层的输出上添加高斯噪声，生成嵌入向量z
        z = self.z_layer(self.Gnoise(enc_h2))
        # z(1350,64)
        # 嵌入向量z和第二个GNN层的输出 放到第二层的attention机制中，计算加权融合后的输出，去掉多余的维度
        z1 = (self.attn2(z, h2)).squeeze(0)+z
        # attention_layer = AttentionLayer()
        # z = attention_layer(z1)
        #decoder
        A_pred = dot_product_decode(h2)   # 第二个GNN层的输出放到预测邻接矩阵函数中，得到预测的邻接矩阵
        dec_h1 = F.relu(self.dec_1(z))     # 解码-第一层
        dec_h2 = F.relu(self.dec_2(dec_h1))  # 解码-第二层
        
        pi = PiAct(self.calcu_pi(dec_h2))
        mean = MeanAct(self.calcu_mean(dec_h2))
        disp = DispAct(self.calcu_disp(dec_h2))        
        return z, A_pred, pi, mean, disp   # 嵌入向量，预测的邻接矩阵