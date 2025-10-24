import os
import math
import random
import argparse
import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFilter
from tqdm import tqdm
import numpy as np

def exists(x):
    return x is not None


def default(val, d):
    return val if exists(val) else d

class EMA:
    def __init__(self,model,decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}
    def update(self):
        for k, v in self.model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(),alpha=1 - self.decay)
    def copy_to(self,model):
        model.load_state_dict(self.shadow)
    
class SRDataset(Dataset):
    def __init__(self,hr_folder,hr_size=256,scale=4,transforms_hr=None,augment=True):
        super().__init__()
        self.files = [os.path.join(hr_folder,f) for f in os.listdir(hr_folder) if f.lower().endswith(('png','jpg','jpeg'))]
        self.hr_size = hr_size
        self.scale = scale
        self.augment = augment
        self.transforms_hr = default(transforms_hr,transforms.Compose([
            transforms.RandomCrop(hr_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]))
    
    def degrade(self,img:Image.Image) -> Image.Image:
        if random.random() < 0.5:
            r = random.uniform(0.6,1.6)
            img = img.filter(ImageFilter.GaussianBlur(radius=r))
        lr_size = (img.width// self.scale,img.height // self.scale)
        img_lr = img.resize(lr_size,resample=Image.BICUBIC)

        if random.random() < 0.5:
            from io import BytesIO
            buf = BytesIO()
            q = random.randint(60,95)
            img_lr.save(buf, format='JPEG', quality=q)
            buf.seek(0)
            img_lr = Image.open(buf)
        
        if random.random() < 0.3:
            arr = np.array(img_lr).astype(np.float32)
            sigma = random.uniform(0.0, 10.0)
            arr += np.random.normal(0, sigma, arr.shape)
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            img_lr = Image.fromarray(arr)
        return img_lr


    def __len__(self):
        return len(self.files)


    def __getitem__(self, idx):
        p = self.files[idx]
        hr = Image.open(p).convert('RGB')
        if hr.width < self.hr_size or hr.height < self.hr_size:
            hr = hr.resize((self.hr_size, self.hr_size), Image.LANCZOS)
        hr = self.transforms_hr(hr)
        hr_pil = transforms.ToPILImage()(hr)
        lr_pil = self.degrade(hr_pil)
        lr = transforms.ToTensor()(lr_pil)
        return {'lr': lr, 'hr': hr}
    
class SRDatasetFull(Dataset):
    def __init__(self, hr_folder, scale=4):
        super().__init__()
        self.files = [os.path.join(hr_folder, f)
                      for f in os.listdir(hr_folder)
                      if f.lower().endswith(('png', 'jpg', 'jpeg'))]
        self.scale = scale

    def degrade(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.5:
            r = random.uniform(0.6, 1.6)
            img = img.filter(ImageFilter.GaussianBlur(radius=r))
        lr_size = (img.width // self.scale, img.height // self.scale)
        img_lr = img.resize(lr_size, resample=Image.BICUBIC)
        return img_lr

    def __getitem__(self, idx):
        hr = Image.open(self.files[idx]).convert("RGB")
        lr = self.degrade(hr)
        hr_tensor = transforms.ToTensor()(hr)
        lr_tensor = transforms.ToTensor()(lr)
        return {"hr": hr_tensor, "lr": lr_tensor}

    def __len__(self):
        return len(self.files)


class Downsample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        
        self.op = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=0)

    def forward(self, x):
        if isinstance(self.op, nn.Conv2d):
            x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return self.op(x)

class Upsample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()

        self.conv = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1)
        self.with_conv = True

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.with_conv:
            x = self.conv(x)
        return x


class ResBlock(nn.Module):
    def __init__(self, in_ch,out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(32,in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch,out_ch,3,padding=1),
            nn.GroupNorm(32,out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch,out_ch,3,padding=1)
        )

        self.skip =nn.Conv2d(in_ch,out_ch,1) if in_ch != out_ch else nn.Identity()
    def forward(self,x):
        return self.block(x) + self.skip(x)

def normalization(channels):
    num_groups = min(32, channels)
    while num_groups > 1 and channels % num_groups != 0:
        num_groups -= 1
    return nn.GroupNorm(num_groups=num_groups, num_channels=channels, eps=1e-6)

class SelfAttention2d(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = normalization(channels)  
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        
    def forward(self, x, cond=None):
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.reshape(B, C, H * W).permute(0, 2, 1) 
        h, _ = self.attn(h, h, h)
        h = h.permute(0, 2, 1).reshape(B, C, H, W)  
        return x + h

class Encoder(nn.Module):
    def __init__(self,z_channels=4):
        super().__init__()
        self.conv_in = nn.Conv2d(3,128,3,padding=1)

        self.down1 = nn.Sequential(ResBlock(128,128),Downsample(128))
        self.down2 = nn.Sequential(ResBlock(128,256),Downsample(256))
        self.down3 = nn.Sequential(ResBlock(256,512),SelfAttention2d(512),Downsample(512))

        self.mid = nn.Sequential(ResBlock(512,512),SelfAttention2d(512),ResBlock(512,512))
        self.conv_out = nn.Conv2d(512,z_channels * 2,3,padding=1)
    def forward(self,x):
        h = self.conv_in(x)
        h = self.down1(h)
        h =self.down2(h)
        h = self.down3(h)

        stats = self.conv_out(h)
        mean,logvar = stats.chunk(2,dim=1)
        return mean,logvar


class Decoder(nn.Module):
    def __init__(self, z_channels =4):
        super().__init__()
        self.conv_in = nn.Conv2d(z_channels,512,3,padding=1)

        self.mid = nn.Sequential(ResBlock(512,512),SelfAttention2d(512),ResBlock(512,512))
        self.up1 = nn.Sequential(Upsample(512),ResBlock(512,256))
        self.up2 = nn.Sequential(Upsample(256),ResBlock(256,128))
        self.up3 = nn.Sequential(Upsample(128),ResBlock(128,128))

        self.conv_out = nn.Sequential(
            nn.GroupNorm(32,128),
            nn.SiLU(),
            nn.Conv2d(128,3,3,padding=1)
        )
    def forward(self,z):
        h = self.conv_in(z)
        h=self.mid(h)
        h=self.up1(h)
        h=self.up2(h)
        h=self.up3(h)
        return self.conv_out(h)

class VAE(nn.Module):
    def __init__(self,z_channels=4):
        super().__init__()
        self.encoder = Encoder(z_channels)
        self.decoder = Decoder(z_channels)
    def parameterize(self,mean,logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mean + eps * std
    def encode(self, x, sample=True):
        mean, logvar = self.encoder(x)
        if sample:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mean + eps * std
        else:
            z = mean
        z = torch.nan_to_num(z, nan=0.0)
        return z, mean, logvar
    def decode(self, z):
        return self.decoder(z)

    def forward(self,x):
        mean,logvar = self.encoder(x)
        z = self.parameterize(mean,logvar)
        recon =self.decoder(z)
        return recon,mean,logvar


def linear_beta_scheduler(timesteps,beta_start=1e-4,beta_end=0.02):
    return torch.linspace(beta_start,beta_end,timesteps)

def cosine_beta_scheduler(timesteps,s=0.008):
    steps = timesteps +1
    x= torch.linspace(0,timesteps,steps)
    alpha_cumprod = torch.cos(((x/timesteps)+s)/(1+s) * math.pi * 0.5) **2
    alpha_cumprod = alpha_cumprod / alpha_cumprod[0]
    betas = 1 - (alpha_cumprod[1:]/alpha_cumprod[:-1])
    return betas.clamp(0.0001,0.999)

class NoiseScheduler:
    def __init__(self,timesteps=1000,device='cuda',schedule='cosine'):
        self.timesteps = timesteps
        self.device=device
        if schedule == 'cosine':
            betas = cosine_beta_scheduler(timesteps)
        else:
            betas = linear_beta_scheduler(timesteps)

        alphas=1. -betas
        alpha_cumprod = torch.cumprod(alphas,dim=0)
        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alpha_cumprod = alpha_cumprod.to(device)
        self.sqrt_alphas_cumprod = torch.sqrt(alpha_cumprod).to(device)
        self.sqrt_one_minus_alpha_cumprod =torch.sqrt(1- alpha_cumprod).to(device)

    def q_sample(self,x0,t,eps=None):
        if eps is None:
            eps = torch.randn_like(x0)
        a = self.sqrt_alphas_cumprod[t].view(-1,1,1,1)
        b = self.sqrt_one_minus_alpha_cumprod[t].view(-1,1,1,1)
        return a * x0 +b *eps,eps


class ResBlockUnet(nn.Module):

    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.norm1 = normalization(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = normalization(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_ch)
        )

        
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        
        if t_emb is not None:
            te = self.time_proj(t_emb) 
            h = h + te[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return self.skip(x) + h

class LatentUnet(nn.Module):
    def __init__(self,
                 z_channels=4,           
                 cond_channels=4,        
                 base_ch=256,            
                 ch_mults=(1, 2, 4, 4),  
                 num_res_blocks=2,
                 time_emb_dim=128):
        super().__init__()

        if time_emb_dim is None:
            time_emb_dim = base_ch * 4

        self.z_channels = z_channels
        self.cond_channels = cond_channels
        self.base_ch = base_ch
        self.ch_mults = ch_mults
        self.num_res_blocks = num_res_blocks
        self.time_emb_dim = time_emb_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.GELU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim)
        )

        self.conv_in = nn.Conv2d(z_channels + cond_channels, base_ch, kernel_size=3, padding=1)

      
        channels = [base_ch * m for m in ch_mults]  
        self.downs = nn.ModuleList()
        curr_ch = base_ch

        for i, ch_out in enumerate(channels):
            layers = []
            
            for _ in range(num_res_blocks):
                layers.append(ResBlockUnet(curr_ch, ch_out, time_emb_dim))
                curr_ch = ch_out
            
            if i > 0 and i < len(channels) - 1:
                layers.append(SelfAttention2d(curr_ch))
            
            if i != len(channels) - 1:
                layers.append(nn.Conv2d(curr_ch, curr_ch, kernel_size=3, stride=2, padding=1))
            self.downs.append(nn.Sequential(*layers))

        
        self.mid1 = ResBlockUnet(curr_ch, curr_ch, time_emb_dim)
        self.mid_attn = SelfAttention2d(curr_ch)
        self.mid2 = ResBlockUnet(curr_ch, curr_ch, time_emb_dim)

       
        self.ups = nn.ModuleList()
        rev_channels = list(reversed(channels))  
        curr_ch = rev_channels[0]  

        for i, ch_out in enumerate(rev_channels):
            layers = []
      
            if i != 0:
                
                layers.append(nn.ConvTranspose2d(curr_ch, ch_out, kernel_size=2, stride=2))
                curr_ch = ch_out
          
            in_ch_first = curr_ch * 2
            layers.append(ResBlockUnet(in_ch_first, ch_out, time_emb_dim))
            for _ in range(num_res_blocks - 1):
                layers.append(ResBlockUnet(ch_out, ch_out, time_emb_dim))
           
            if i > 0 and i < len(rev_channels) - 1:
                layers.append(SelfAttention2d(ch_out))
            curr_ch = ch_out
            self.ups.append(nn.Sequential(*layers))

        
        self.conv_out = nn.Sequential(
            normalization(channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], z_channels, kernel_size=3, padding=1)
        )

    def forward(self, z, t_emb, z_cond=None):
       
        B = z.shape[0]
        device = z.device
       
        if z_cond is None:
            z_cond_resized = torch.zeros((B, self.cond_channels, z.shape[2], z.shape[3]), device=device, dtype=z.dtype)
        else:
            z_cond_resized = F.interpolate(z_cond, size=(z.shape[2], z.shape[3]), mode='bilinear', align_corners=False)
         

        h = torch.cat([z, z_cond_resized], dim=1) 
        h = self.conv_in(h) 

        skips = []
        for down in self.downs:
            
            for layer in down:
                
                if isinstance(layer, ResBlockUnet):
                    h = layer(h, t_emb)
                elif isinstance(layer, SelfAttention2d):
                    h = layer(h)
                else:
                    skips.append(h)
                    h = layer(h)
            pass


        h = torch.cat([z, z_cond_resized], dim=1)
        h = self.conv_in(h)
        skips = []
        for i, down in enumerate(self.downs):
            for layer in down:
                if isinstance(layer, ResBlockUnet):
                    h = layer(h, t_emb)
                elif isinstance(layer, SelfAttention2d):
                    h = layer(h)
                else:
                    skips.append(h)
                    h = layer(h)
            if len(skips) < i + 1:
                skips.append(h)


        h = self.mid1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid2(h, t_emb)

        for up_block in self.ups:
            
            skip = skips.pop()  
            first_res_encountered = False
            for layer in up_block:
                if isinstance(layer, nn.ConvTranspose2d):
                  
                    h = layer(h)
                    
                    if skip.shape[2:] != h.shape[2:]:
                        skip = F.interpolate(skip, size=h.shape[2:], mode='nearest')
                elif isinstance(layer, ResBlockUnet) and not first_res_encountered:
                    h = torch.cat([h, skip], dim=1)
                    h = layer(h, t_emb)
                    first_res_encountered = True
                elif isinstance(layer, ResBlockUnet):
                    h = layer(h, t_emb)
                elif isinstance(layer, SelfAttention2d):
                    h = layer(h)
                else:
                    h = layer(h)

        out = self.conv_out(h)
        return out

    
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim,dim*4),
            nn.GELU(),
            nn.Linear(dim*4,dim)
        )
    def forward(self,t):
        half = self.dim //2
        emb = math.log(10000) /(half -1)
        emb = torch.exp(torch.arange(half,device=t.device)* -emb)
        emb= t[:,None].float() * emb[None,:]
        emb = torch.cat([torch.sin(emb),torch.cos(emb)],dim=1)
        return self.mlp(emb)

class OneStepStudent(nn.Module):
    def __init__(self,z_channels=256,base_ch=192):
        super().__init__()
        self.conv_in = nn.Conv2d(z_channels,base_ch,3,padding=1)
        self.down =nn.Sequential(
            nn.Conv2d(base_ch,base_ch*2,3,stride=2,padding=1),
            nn.GELU(),
            nn.Conv2d(base_ch*2,base_ch*4,3,stride=2,padding=1),
            nn.GELU()
        )
        self.up = nn.Sequential(
            nn.ConvTranspose2d(base_ch*4,base_ch*2,4,stride=2,padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(base_ch*2,base_ch,4,stride=2,padding=1),
            nn.GELU()
        )
        self.conv_out = nn.Conv2d(base_ch,z_channels,3,padding=1)
    
    def forward(self,z_lr):
        h = self.conv_in(z_lr)
        h=self.down(h)
        h=self.up(h)
        return self.conv_out(h)


@torch.no_grad()
def ddim_sample(
    model,
    noise_schedule,
    z_lr,
    time_emb_module,
    steps=50,
    eta=0.0,
    noise_strength=1.0,
    guidance_scale=7.0,
    device='cuda'
):
  
    b = z_lr.shape[0]
    timesteps = noise_schedule.timesteps
    seq = np.linspace(timesteps - 1, 0, steps).astype(int)

    z = z_lr + noise_strength * torch.randn_like(z_lr)

    for i, t in enumerate(seq):
        t_tensor = torch.full((b,), t, dtype=torch.long, device=device)
        t_emb = time_emb_module(t_tensor)

        v_cond = model(z, t_emb, z_lr)

        v_uncond = model(z, t_emb, torch.zeros_like(z_lr))

        v_pred = v_uncond + guidance_scale * (v_cond - v_uncond)

        a_t = noise_schedule.alpha_cumprod[t].to(device)
        a_prev = noise_schedule.alpha_cumprod[t - 1].to(device) if t > 0 else torch.tensor(1.0, device=device)
        sqrt_a_t = torch.sqrt(a_t)
        sqrt_1_a_t = torch.sqrt(1 - a_t)

        x0_pred = sqrt_a_t * z - sqrt_1_a_t * v_pred
        x0_pred = torch.clamp(x0_pred, -1.5, 1.5)

        sigma_t = eta * torch.sqrt((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev))
        dir_xt = torch.sqrt(1 - a_prev - sigma_t**2) * (-v_pred)

        z = torch.sqrt(a_prev) * x0_pred + dir_xt
        if t > 0:
            z += sigma_t * torch.randn_like(z)

    return z


def train_vae(vae: VAE, dataloader: DataLoader, device='cuda', epochs=10, lr=1e-4, save_path='checkpoints/vae.pt'):
    vae.to(device)
    opt = torch.optim.AdamW(vae.parameters(), lr=lr)
    lpips_loss_fn = lpips.LPIPS(net='vgg').to(device)
    model_filename = f"checkpoints/vae.pt"
    checkpoint = torch.load(model_filename, map_location="cuda") 
    vae.load_state_dict(checkpoint["model"])
    epoch = 20
    for epoch in range(epoch,epochs):
        pbar = tqdm(dataloader, desc=f"[VAE] Epoch {epoch}", unit='batch')
        for it, batch in enumerate(pbar):
            hr = batch['hr'].to(device)

            recon, mean, logvar = vae(hr)

            loss_mse = F.mse_loss(recon, hr)
            loss_lpips = lpips_loss_fn(recon, hr).mean()
            loss_kl = -0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp())
            loss = loss_mse + 0.1 * loss_lpips + 1e-6 * loss_kl

            opt.zero_grad()
            loss.backward()
            opt.step()

            pbar.set_postfix({"loss": loss.item(), "mse": loss_mse.item(), "lpips": loss_lpips.item(), "kl": loss_kl.item()})

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
        'epoch': epoch,
        'model_state_dict': vae.state_dict(),
        'optimizer_state_dict': opt.state_dict(),
        }, model_filename)

    return vae

def normalize_latent(z):
    mean = z.mean(dim=[1,2,3], keepdim=True)
    std = z.std(dim=[1,2,3], keepdim=True)
    z_norm = (z - mean) / (std + 1e-6)
    z_norm = z_norm * 0.18215
    return z_norm

def tile_sample_conditional(
    teacher, vae, noise_sched, time_emb,
    z_lr_full, scale=6.0,
    tile_size=64, overlap=16, steps=100, device='cuda'
):
    _, _, H, W = z_lr_full.shape
    stride = tile_size - overlap

    z_accum = torch.zeros_like(z_lr_full)
    weight_accum = torch.zeros_like(z_lr_full)

    for y in range(0, H, stride):
        for x in range(0, W, stride):
            y_start = y
            x_start = x
            y_end = min(y_start + tile_size, H)
            x_end = min(x_start + tile_size, W)

            valid_y = slice(y_start, y_end)
            valid_x = slice(x_start, x_end)

            patch = z_lr_full[:, :, valid_y, valid_x]
            h_valid, w_valid = patch.shape[2], patch.shape[3]

            tile_lr = torch.zeros((1, z_lr_full.shape[1], tile_size, tile_size), device=device)
            tile_lr[:, :, :h_valid, :w_valid] = patch

            z_tile = ddim_sample(
                teacher, noise_sched,
                z_lr=tile_lr / scale,
                time_emb_module=time_emb,
                steps=steps,
                device=device
            )

            # acumula apenas o pedaço válido
            z_accum[:, :, valid_y, valid_x] += z_tile[:, :, :h_valid, :w_valid]
            weight_accum[:, :, valid_y, valid_x] += 1.0


    # normaliza pela média ponderada
    weight_accum = weight_accum.clamp_min(1e-8)
    H_out, W_out = z_lr_full.shape[2:]
    z_final = z_accum[:, :, :H_out, :W_out] / weight_accum[:, :, :H_out, :W_out]

    # decode final via VAE
    img_final = vae.decode(torch.clamp(z_final * scale, -scale, scale))
    img_final = (img_final.clamp(-1, 1) + 1) / 2.0

    return img_final



def train_latent_diffusion(vae: VAE, teacher: LatentUnet,dataloader: DataLoader,testloader:DataLoader,dsFull:DataLoader,
                           noise_sched: NoiseScheduler, device='cuda',
                           epochs=1, lr=1e-4, save_path='checkpoints/teacher.pt',
                           ema_decay=0.99997):

    vae.to(device).eval()
    for p in vae.parameters():
        p.requires_grad = False   

    teacher.to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=lr)
    ema = EMA(teacher, decay=ema_decay)
    time_emb = TimeEmbedding(128).to(device)
    epoch=0
    if os.path.exists('checkpoints/teacher.pt'):
        model_filename = save_path
        checkpoint = torch.load(model_filename)
        epoch = checkpoint['epoch'] +1
        print(f'Preloading model {model_filename}')
        teacher.load_state_dict(checkpoint['model_state_dict'])
        opt.load_state_dict(checkpoint['optimizer_state_dict'])
        for g in opt.param_groups:
            g['lr'] = 1e-5  
        ema.shadow = checkpoint['ema']

    for epoch in range(epoch,epochs):
        pbar = tqdm(dataloader, desc=f"[TEACHER] Epoch {epoch}", unit='batch')
        for it, batch in enumerate(pbar):
            hr = batch['hr'].to(device)
            lr = batch['lr'].to(device)


            with torch.no_grad():
                z_hr, mu_hr, logvar_hr = vae.encode(hr)
                z_lr, mu_lr, logvar_lr = vae.encode(lr)
                eps = torch.randn_like(z_hr)

                scale = 6.0

                z_hr_scaled = z_hr / scale
                z_lr_scaled = z_lr / scale
                eps_scaled = eps / scale



            B = z_hr.shape[0]
            t = torch.randint(0, noise_sched.timesteps, (B,), device=device)

            eps = torch.randn_like(z_hr)
            z_t, _ = noise_sched.q_sample(z_hr_scaled, t, eps=eps_scaled)

            t_emb = time_emb(t)

            v_pred = teacher(z_t, t_emb, z_lr_scaled)

            a_t = noise_sched.alpha_cumprod[t].view(-1,1,1,1).to(device) 
            sqrt_a_t = torch.sqrt(a_t)
            sqrt_1_a_t = torch.sqrt(1 - a_t)
            v_target = sqrt_a_t * eps_scaled - sqrt_1_a_t * z_hr_scaled


            loss_v = F.mse_loss(v_pred, v_target)

            z0_pred_scaled = sqrt_a_t * z_t - sqrt_1_a_t * v_pred
            z0_pred = z0_pred_scaled * scale    
            z_hr_orig = z_hr
            img_pred = vae.decode(torch.clamp(z0_pred, -6, 6))
            img_target = vae.decode(torch.clamp(z_hr_orig, -6, 6))    
            loss_img = F.l1_loss(img_pred, img_target)
            loss = loss_v + 0.1 * loss_img


            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
            ema.update()

            if it % 100 == 0:
                print(f"[DEBUG] v_pred std: {v_pred.std().item():.4f}, "
                        f"v_target std: {v_target.std().item():.4f}, "
                        f"z0_pred_scaled std: {z0_pred_scaled.std().item():.4f}, "
                        f"loss: {loss.item():.4f}")
        teacher.eval()
        if epoch % 5 == 0:
            with torch.no_grad():
                batch = next(iter(testloader))
                x_lr = batch["lr"].to(device)
                z_lr, _, _ = vae.encode(x_lr)

                sample = next(iter(dsFull))
                
                x_lr_full = sample["lr"].to(device)
                z_lr_full, _, _ = vae.encode(x_lr_full)

                backup = {k: v.clone() for k, v in teacher.state_dict().items()}
                ema.copy_to(teacher)
                img_sr = tile_sample_conditional(
                    teacher, vae, noise_sched, time_emb,
                    z_lr_full=z_lr_full,
                    scale=6.0,
                    tile_size=64, 
                    overlap=8,
                    steps=200,
                    device=device
                )
                vutils.save_image(img_sr, "samples/sr_full.png")

                img = vae.decode(torch.clamp(z0_pred_scaled * scale, -6, 6))
                vutils.save_image((img.clamp(-1,1)+1)/2, "debug_z0_pred.png")
            
                z_sample = ddim_sample(teacher, noise_sched, z_lr / 6.0, time_emb, steps=200, device=device)


                teacher.load_state_dict(backup)

                print("z_sample stats:", z_sample.min(), z_sample.max(), z_sample.mean(), z_sample.std())

                img = vae.decode(torch.clamp(z_sample * 6.0, -6, 6)) 
                img = (img.clamp(-1, 1) + 1) / 2.0  
                os.makedirs("samples", exist_ok=True)
                vutils.save_image(img, f"samples/sample_epoch_{epoch}.png")
        teacher.train()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
        'epoch': epoch,
        'model_state_dict': teacher.state_dict(),
        'optimizer_state_dict': opt.state_dict(),
        "ema": ema.shadow
        }, save_path)

    return teacher, ema


if __name__ == '__main__':


    parser = argparse.ArgumentParser()
    parser.add_argument('--hr_folder', type=str, default='./DIV2K/train_HR')
    parser.add_argument('--test_folder', type=str, default='./DIV2K/val_HR')
    parser.add_argument('--phase', type=str,
                        choices=['train_vae', 'train_teacher'],
                        default='train_teacher')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = args.device

    HR_SIZE = 256
    SCALE = 4
    BATCH = 16
    Z_CHANNELS =4

    vae = VAE(z_channels=4)
    teacher = LatentUnet()

    if args.phase == 'train_vae':
        ds = SRDataset(args.hr_folder, hr_size=HR_SIZE, scale=SCALE)
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True)
        train_vae(vae, dl, device=device, epochs=100, lr=1e-4, save_path='checkpoints/vae.pt')


    elif args.phase == 'train_teacher':
        ds = SRDataset(args.hr_folder, hr_size=HR_SIZE, scale=SCALE)
        dlr =SRDataset(args.test_folder,hr_size=HR_SIZE,scale=SCALE)
        dsFull = SRDatasetFull(args.test_folder)
        dtest = DataLoader(dlr, batch_size=1, shuffle=True, num_workers=4, pin_memory=True)
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True)
        dlFull = DataLoader(dsFull,batch_size=1, shuffle=True, num_workers=4, pin_memory=True)
        ns = NoiseScheduler(timesteps=1000, device=device)

        
        if os.path.exists('checkpoints/vae.pt'):
            checkpoint = torch.load('checkpoints/vae.pt')

            vae.load_state_dict(checkpoint['model_state_dict'])
        else:
            raise FileNotFoundError("Precisa treinar o VAE primeiro com phase=train_vae")

        train_latent_diffusion(vae, teacher,dl,dtest,dlFull, ns, device=device, epochs=400, lr=1e-4,
                               save_path='checkpoints/teacher.pt')
