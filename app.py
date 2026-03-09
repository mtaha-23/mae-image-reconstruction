import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import math

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='MAE Image Reconstruction',
    page_icon='🎭',
    layout='wide'
)

# ── Model definitions (copy from notebook) ────────────────────────────────────
def get_1d_sincos_pos_embed(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / (10000 ** omega)
    pos   = pos.reshape(-1)
    out   = np.einsum('m,d->md', pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid_w, grid_h = np.meshgrid(grid_w, grid_h)
    emb_h  = get_1d_sincos_pos_embed(embed_dim // 2, grid_h.reshape(-1))
    emb_w  = get_1d_sincos_pos_embed(embed_dim // 2, grid_w.reshape(-1))
    emb    = np.concatenate([emb_h, emb_w], axis=1)
    if cls_token:
        emb = np.concatenate([np.zeros([1, embed_dim]), emb], axis=0)
    return emb


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return self.norm(x)


class RandomMasking(nn.Module):
    def __init__(self, mask_ratio=0.75):
        super().__init__()
        self.mask_ratio = mask_ratio

    def forward(self, x):
        B, N, D  = x.shape
        num_keep = int(N * (1 - self.mask_ratio))
        noise       = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep    = ids_shuffle[:, :num_keep]
        x_visible   = torch.gather(x, dim=1,
                          index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask = torch.ones(B, N, device=x.device)
        mask[:, :num_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_visible, mask, ids_restore


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.qkv  = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None):
        super().__init__()
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = MultiHeadSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp   = MLP(embed_dim, int(embed_dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MAEEncoder(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3,
                 embed_dim=768, depth=12, num_heads=12,
                 mlp_ratio=4.0, mask_ratio=0.75):
        super().__init__()
        self.grid_size   = img_size // patch_size
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, embed_dim))
        pe = get_2d_sincos_pos_embed(embed_dim, self.grid_size, cls_token=True)
        self.register_buffer('pos_embed', torch.from_numpy(pe).float().unsqueeze(0))
        self.masking = RandomMasking(mask_ratio)
        self.blocks  = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.patch_embed(x) + self.pos_embed[:, 1:, :]
        x, mask, ids_restore = self.masking(x)
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x   = torch.cat([cls, x], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x), mask, ids_restore


class MAEDecoder(nn.Module):
    def __init__(self, num_patches=196, patch_size=16,
                 encoder_embed_dim=768, decoder_embed_dim=384,
                 depth=12, num_heads=6, mlp_ratio=4.0, in_channels=3):
        super().__init__()
        self.decoder_embed_dim  = decoder_embed_dim
        self.encoder_to_decoder = nn.Linear(encoder_embed_dim, decoder_embed_dim)
        self.mask_token         = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        pe = get_2d_sincos_pos_embed(decoder_embed_dim, int(num_patches**0.5), cls_token=True)
        self.register_buffer('pos_embed', torch.from_numpy(pe).float().unsqueeze(0))
        self.blocks = nn.ModuleList([
            TransformerBlock(decoder_embed_dim, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm     = nn.LayerNorm(decoder_embed_dim)
        self.pred_head = nn.Linear(decoder_embed_dim, patch_size * patch_size * in_channels)

    def forward(self, latent, ids_restore):
        B, _, _ = latent.shape
        N       = ids_restore.shape[1]
        N_vis   = latent.shape[1] - 1
        x       = self.encoder_to_decoder(latent)
        mask_tokens = self.mask_token.expand(B, N - N_vis, -1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1,
                 index=ids_restore.unsqueeze(-1).expand(-1, -1, self.decoder_embed_dim))
        x  = torch.cat([x[:, :1, :], x_], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.pred_head(self.norm(x)[:, 1:, :])


class MAE(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3,
                 encoder_embed_dim=768, encoder_depth=12, encoder_num_heads=12,
                 decoder_embed_dim=384, decoder_depth=12, decoder_num_heads=6,
                 mlp_ratio=4.0, mask_ratio=0.75, norm_pix_loss=True):
        super().__init__()
        self.patch_size    = patch_size
        self.in_channels   = in_channels
        self.num_patches   = (img_size // patch_size) ** 2
        self.norm_pix_loss = norm_pix_loss
        self.encoder = MAEEncoder(img_size, patch_size, in_channels,
                                  encoder_embed_dim, encoder_depth, encoder_num_heads, mlp_ratio, mask_ratio)
        self.decoder = MAEDecoder(self.num_patches, patch_size,
                                  encoder_embed_dim, decoder_embed_dim,
                                  decoder_depth, decoder_num_heads, mlp_ratio, in_channels)

    def patchify(self, imgs):
        B, C, H, W = imgs.shape
        p = self.patch_size
        h = H // p
        x = imgs.reshape(B, C, h, p, h, p)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(B, h*h, p*p*C)
        return x

    def unpatchify(self, patches):
        B, N, _ = patches.shape
        p = self.patch_size
        h = int(N ** 0.5)
        C = self.in_channels
        x = patches.reshape(B, h, h, p, p, C)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(B, C, h*p, h*p)
        return x

    def forward(self, imgs):
        latent, mask, ids_restore = self.encoder(imgs)
        pred = self.decoder(latent, ids_restore)
        return pred, mask


# ── Load model ────────────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
device = torch.device('cpu')

@st.cache_resource
def load_model():
    model = MAE(
        img_size=224, patch_size=16, in_channels=3,
        encoder_embed_dim=768, encoder_depth=12, encoder_num_heads=12,
        decoder_embed_dim=384, decoder_depth=12, decoder_num_heads=6,
        mask_ratio=0.75, norm_pix_loss=True
    ).to(device)
    checkpoint = torch.load('mae_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

# ── Helpers ───────────────────────────────────────────────────────────────────
def denormalize(tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(3,1,1)
    std  = torch.tensor(IMAGENET_STD).view(3,1,1)
    return (tensor * std + mean).clamp(0, 1)

def make_masked_image(img, mask, patch_size=16):
    grid     = img.shape[1] // patch_size
    mask_2d  = mask.reshape(grid, grid).unsqueeze(0).float()
    mask_img = F.interpolate(mask_2d.unsqueeze(0), scale_factor=patch_size, mode='nearest')[0]
    img_dn   = denormalize(img)
    gray     = torch.full_like(img_dn, 0.5)
    return img_dn * (1 - mask_img) + gray * mask_img

def to_pil(tensor):
    arr = tensor.clamp(0,1).cpu().permute(1,2,0).numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))

def reconstruct(model, pil_image, mask_ratio):
    model.encoder.masking.mask_ratio = mask_ratio
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    img_tensor = transform(pil_image.convert('RGB')).unsqueeze(0)

    with torch.no_grad():
        pred, mask = model(img_tensor)

    target      = model.patchify(img_tensor)
    mean_p      = target.mean(dim=-1, keepdim=True)
    var_p       = target.var(dim=-1,  keepdim=True)
    pred_unnorm = pred * (var_p + 1e-6).sqrt() + mean_p
    pred_img    = model.unpatchify(pred_unnorm)[0]

    orig   = to_pil(denormalize(img_tensor[0]))
    masked = to_pil(make_masked_image(img_tensor[0], mask[0]))
    recon  = to_pil(denormalize(pred_img))
    return orig, masked, recon


# ── UI ────────────────────────────────────────────────────────────────────────
st.title('🎭 Masked Autoencoder (MAE) — Image Reconstruction')
st.markdown('**Encoder:** ViT-Base/16 (86M) | **Decoder:** ViT-Small/16 (22M) | **Dataset:** TinyImageNet')
st.markdown('---')

with st.sidebar:
    st.header('⚙️ Settings')
    mask_ratio = st.slider('Masking Ratio', 0.1, 0.9, 0.75, 0.05,
                           help='Fraction of patches to mask')
    st.markdown('---')
    st.markdown('**How it works:**')
    st.markdown('1. Image → 196 patches of 16×16')
    st.markdown('2. Random patches masked out')
    st.markdown('3. ViT-Base encodes visible patches')
    st.markdown('4. ViT-Small decodes all patches')

uploaded = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png'])

if uploaded:
    image = Image.open(uploaded).convert('RGB')
    if st.button('🔮 Reconstruct', use_container_width=True):
        with st.spinner('Loading model and reconstructing...'):
            model = load_model()
            orig, masked, recon = reconstruct(model, image, mask_ratio)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader('Original')
            st.image(orig, use_column_width=True)
        with col2:
            st.subheader(f'Masked ({int(mask_ratio*100)}%)')
            st.image(masked, use_column_width=True)
        with col3:
            st.subheader('Reconstruction')
            st.image(recon, use_column_width=True)
else:
    st.info('👆 Upload an image to get started')