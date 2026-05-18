import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

batch_size=12  #batch size
block_size=64  #时间步长，也就是模型一次能看到多少个字符
max_iters=5000 #训练多少步
eval_interval=500 #每隔多少步评估一次模型
learning_rate=3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 10 #评估时用多少个batch来计算平均损失
n_embd = 64 #每个token对应的向量维度，也就是模型的隐藏层维度
n_layers=6 #block的数量，也就是Transformer的层数
dropout=0.2
#-----------------------
torch.manual_seed(1337)

with open("D://jupyter_code/autograd/input.txt", 'r') as f:
    text = f.read()


chars = sorted(list(set(text))) #把文本中出现过的字符去重并排序，得到一个字符列表
vocab_size = len(chars) #字符的数量，也就是词表的大小
stoi = { ch:i for i,ch in enumerate(chars) } #创建一个字典，把每个字符映射到一个整数索引，索引从0开始
itos = { i:ch for i,ch in enumerate(chars) } #创建一个字典，把每个整数索引映射回对应的字符，这样就可以从索引还原回字符了
encode=lambda s: [stoi[c] for c in s] #定义一个函数，把字符串转换成整数索引的列表，使用stoi字典进行映射
decode=lambda l: ''.join([itos[i] for i in l]) #定义一个函数，把整数索引的列表转换回字符串，使用itos字典进行映射，并把字符拼接成一个字符串

data= torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split): #根据split进行batch数据的生成，split可以是'train'或者'val'
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,)) 
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']: #训练和验证集都评估一下
        losses = torch.zeros(eval_iters) 
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out #返回的out是一个字典，包含了训练集和验证集的平均损失

#一个head就是一个自注意力机制，输入和输出都是n_embd维的向量，head_size是每个head的维度，num_heads是head的数量，n_embd必须能被num_heads整除，这样每个head的维度才能是整数
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False) #把n_embd维的输入映射到head_size维，得到key向量
        self.query = nn.Linear(n_embd, head_size, bias=False) #把n_embd维的输入映射到head_size维，得到query向量
        self.value = nn.Linear(n_embd, head_size, bias=False) #把n_embd维的输入映射到head_size维，得到value向量
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) #注册一个buffer，叫tril，是一个下三角矩阵，用来在计算注意力权重时屏蔽掉未来的信息
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)   # (B,T,head_size) 关键字
        q = self.query(x) # (B,T,head_size) 查询
        v = self.value(x) # (B,T,head_size) 实际信息载体

        wei = q @ k.transpose(-2,-1) * C**-0.5 #(B,T,head_size) @ (B,head_size,T) -> (B,T,T) 为了数值稳定性，除以sqrt(C)
        wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf')) #把上三角部分设置为-inf
        wei = F.softmax(wei, dim=-1) #(B,T,T)
        wei = self.dropout(wei) #dropout层，防止过拟合
        out = wei @ v #(B,T,T) @ (B,T,head_size) -> (B,T,head_size)
        return out

#多头注意力机制，就是把多个head的输出拼接起来，然后再投影回n_embd维，这样就可以让模型同时关注输入的不同方面的信息
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)]) #创建num_heads个head，每个head的维度是head_size
        self.proj = nn.Linear(n_embd, n_embd) #把多头的输出投影回n_embd维，因为每个head的输出是head_size维，num_heads个head拼接起来就是num_heads*head_size维，而我们需要把它投影回n_embd维，才能和残差连接的输入维度一致
        self.dropout = nn.Dropout(dropout) #dropout层，防止过拟合

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1) #把每个head的输出拼接起来 (B,T,num_heads*head_size) -> (B,T,n_embd)
        out = self.proj(out) #投影回n_embd维 (B,T,n_embd) -> (B,T,n_embd)
        out = self.dropout(out) #dropout层，防止过拟合
        return out

#前馈神经网络，通常是两层线性层，中间有一个非线性激活函数，输入和输出维度都是n_embd，因为残差连接需要输入和输出维度相同
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd), #把n_embd维的输入映射到4*n_embd维 (通常前馈神经网络的隐藏层维度是输入维度的4倍)
            nn.ReLU(), #激活函数
            nn.Linear(4*n_embd, n_embd), #把4*n_embd维的输出映射回n_embd维 (残差连接需要输入和输出维度相同)
            nn.Dropout(dropout) #dropout层，防止过拟合
        )

    def forward(self, x):
        return self.net(x)

#一个block就是一个多头自注意力机制加一个前馈神经网络，每个部分都有残差连接和层归一化
class block(nn.Module):
    def __init__(self, n_embd, num_heads):
        #n_embd是输入和输出的维度，num_heads是多头注意力机制的头数
        super().__init__()
        head_size = n_embd // num_heads #每个head的维度是n_embd // num_heads,因为多头注意力机制的输出维度是num_heads * head_size，所以head_size = n_embd // num_heads才能保证输出维度是n_embd
        self.sa_head = MultiHeadAttention(num_heads, head_size) #多头自注意力机制
        self.ffwd = FeedForward(n_embd) #前馈神经网络
        self.ln1 = nn.LayerNorm(n_embd) #层归一化
        self.ln2 = nn.LayerNorm(n_embd) #层归一化

    def forward(self, x):
        x = self.sa_head(self.ln1(x)) + x #残差连接
        x = self.ffwd(self.ln2(x)) + x #残差连接
        return x
    

#super simple bigram model
class BigramLanguageModel(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)  #vocav_size,指当前词表大小为65，每个token对应一个n_embd维的向量，这里已经产生向量了
        self.position_embedding_table = nn.Embedding(block_size, n_embd) #block_size是时间长度，目前是64，每个位置对应一个n_embd维的向量
        self.blocks = nn.Sequential(*[block(n_embd, 4) for _ in range(n_layers)],
                                    nn.LayerNorm(n_embd)) #n_layers个block，每个block有4个head，最后再加一个层归一化
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        tok_embd = self.token_embedding_table(idx) # idx输入是语句的token,转化(B,T,C) 词信息，虽然词表是（65，c），但是经过idx索引就是(B,T,C)了
        pos_embd=self.position_embedding_table(torch.arange(idx.shape[1], device=device)) #(T,C) 位置信息，idx.shape[1]是64，也就是时间步长，torch.arange(idx.shape[1])生成一个从0到63的整数序列，表示每个位置的索引，经过position_embedding_table映射成(T,C)的位置信息
        x=tok_embd+pos_embd #(B,T,C)  相加
        x=self.blocks(x) #(B,T,C) 经过多个block
        logits = self.lm_head(x) #(B,T,vocab_size) 线性层
        if targets is None:
            loss = None
        else:
            B,T,C = logits.shape 
            logits = logits.view(B*T, C) #把logits从(B,T,vocab_size)变成(B*T,vocab_size)，这样每一行对应一个时间步的预测结果
            targets = targets.view(B*T) #把targets从(B,T)变成(B*T)，这样每一行对应一个时间步的真实标签
            loss = F.cross_entropy(logits, targets) #计算交叉熵损失，交叉熵包含softmax，logits是(B*T,vocab_size)，targets是(B*T)，每一行对应一个时间步的预测结果和真实标签，交叉熵损失会自动把logits转换成概率分布，并计算损失
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:] # (B,T) 只看最后block_size个token
            logits, loss = self(idx_cond) # (B,T,vocab_size)
            logits = logits[:, -1, :] # (B,vocab_size) 只看最后一个时间步的logits，因为我们要根据最后一个token来预测下一个token
            probs = F.softmax(logits, dim=-1) # (B,vocab_size) 把logits转换成概率分布
            idx_next = torch.multinomial(probs, num_samples=1) #根据probs，进行概率采样
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
    
model = BigramLanguageModel()
model = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in tqdm(range(max_iters)):    
    if (iter+1) % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
context = torch.zeros((1,1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))