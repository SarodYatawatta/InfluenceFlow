import torch
import torch.nn as nn
import torch.nn.functional as F

def bunch_layers(n_layers, n_dim):
    '''
    helper function to create n_layers, n_dim dimension
    '''
    layers=[]
    for i in range(n_layers):
        layers.append(nn.Linear(n_dim,n_dim))
        layers.append(nn.SiLU())
    return layers

def soft_clamp(x, lo, hi):
    """
    Smooth clamp of x into (lo, hi), unlike torch.clamp the gradient never
    becomes exactly zero, so values that reach a bound can still come back.
    Close to identity for lo << x << hi.
    """
    x = hi - F.softplus(hi - x)
    x = lo + F.softplus(x - lo)
    return x

class BaseDist(nn.Module):
    def __init__(self, in_dim, context_dim, hidden_dim, cov_xdim=0):
        """
        in_dim: input/output dimension of flow
        context_dim: context dimension
        hidden_dim: hidden layer dimension
        cov_xdim: extra dimension of lowrank covariance model, if 0
        covariance is diagonal, if > 1, covariance = sigma^2 I + V V^T
        where V: in_dim x cov_xdim tall matrix
        """
        super().__init__()
        assert(cov_xdim <= in_dim and cov_xdim >= 0)
        self.fc1 = nn.Linear(context_dim, hidden_dim)
        self.act1 = nn.SiLU()
        self.fcmu = nn.Linear(hidden_dim, in_dim)
        self.fclogsigma= nn.Linear(hidden_dim, in_dim)
        # limit max value of covariance, to stop blowing up
        self.min_logsigma=-20.0
        self.max_logsigma=3.0

        nn.init.xavier_normal_(self.fcmu.weight)
        nn.init.zeros_(self.fcmu.bias)
        nn.init.zeros_(self.fclogsigma.weight)
        nn.init.zeros_(self.fclogsigma.bias)

        # setup extra covariance model if necessary
        self.cov_lrank=0
        self.in_dim=in_dim
        if cov_xdim > 0:
            self.cov_lrank=cov_xdim
            self.fcV = nn.Linear(hidden_dim, in_dim*self.cov_lrank)
            nn.init.zeros_(self.fcV.weight)
            # avoid being stuck at V=0 stationary point
            nn.init.normal_(self.fcV.bias,std=1e-2)

    def forward(self, ctx):
        x = self.act1(self.fc1(ctx))
        mu=self.fcmu(x)
        logsigma=self.fclogsigma(x)
        logsigma=soft_clamp(logsigma,self.min_logsigma,self.max_logsigma)

 
        if self.cov_lrank > 0:
            V= self.fcV(x).view(-1, self.in_dim, self.cov_lrank)
            base_dist=torch.distributions.LowRankMultivariateNormal(mu, cov_factor=V, cov_diag=torch.exp(2*logsigma), validate_args=False)
        else: 
            base_dist = torch.distributions.Independent(torch.distributions.Normal(mu, torch.exp(logsigma)),reinterpreted_batch_ndims=1)

        return base_dist


class FiLMResidualBlock(nn.Module):
    def __init__(self, hidden_dim, context_embed_dim):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Projects context embedding into scale (gamma) and shift (beta)
        self.film = nn.Linear(context_embed_dim, hidden_dim * 2)

        # Zero-init final weights so the block starts as an identity mapping
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, ctx_embed):
        h = self.act(self.fc1(x))

        # Apply FiLM modulation: (1 + gamma) * h + beta
        gamma, beta = self.film(ctx_embed).chunk(2, dim=-1)
        h = (1.0 + gamma) * h + beta

        h = self.fc2(h)
        return x + h


class ConditionalAffineCoupling(nn.Module):
    def __init__(self, dim, context_embed_dim, hidden_dim=128, num_blocks=2):
        super().__init__()
        self.half_dim = dim // 2
        out_dim = (dim - self.half_dim) * 2

        self.in_proj = nn.Sequential(
            nn.Linear(self.half_dim + context_embed_dim, hidden_dim),
            nn.SiLU()
        )
        self.blocks = nn.ModuleList([
            FiLMResidualBlock(hidden_dim, context_embed_dim)
            for _ in range(num_blocks)
        ])
        self.out_proj = nn.Linear(hidden_dim, out_dim)

        # Zero-init output layer so the coupling layer starts as identity
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # scaling parameter to prevent blowup, keep ~ 2 as exp(2) 
        self.scale_factor=2.0

    def _get_params(self, x_a, ctx_embed):
        h = self.in_proj(torch.cat([x_a, ctx_embed], dim=-1))
        for block in self.blocks:
            h = block(h, ctx_embed)
        s, t = self.out_proj(h).chunk(2, dim=-1)
        s = self.scale_factor*torch.tanh(s/(self.scale_factor))  # Prevents exploding exponentials
        return s.to(x_a.dtype), t.to(x_a.dtype)

    def forward(self, x, ctx_embed):
        x_a, x_b = x[:, :self.half_dim], x[:, self.half_dim:]
        s, t = self._get_params(x_a, ctx_embed)

        y_a = x_a
        y_b = x_b * torch.exp(s) + t
        log_det = s.sum(dim=-1)

        return torch.cat([y_a, y_b], dim=-1), log_det

    def inverse(self, y, ctx_embed):
        y_a, y_b = y[:, :self.half_dim], y[:, self.half_dim:]
        s, t = self._get_params(y_a, ctx_embed)

        x_a = y_a
        x_b = (y_b - t) * torch.exp(-s)

        return torch.cat([x_a, x_b], dim=-1)


def _swap_halves_perm(dim, generator):
    """
    Permutation that moves the transformed half (x_b) to the front
    and the untouched half (x_a) to the back, each half shuffled randomly.
    So every dimension is transformed at least every other layer (for odd dim
    one dimension of x_b stays in x_b), while still mixing dimensions.
    """
    half = dim // 2
    a = torch.arange(0, half)
    b = torch.arange(half, dim)
    a = a[torch.randperm(len(a), generator=generator)]
    b = b[torch.randperm(len(b), generator=generator)]
    return torch.cat([b, a])


class ConditionalFlow(nn.Module):
    def __init__(self, dim, context_dim, num_layers=6, hidden_dim=128, num_blocks=2, cov_xdim=0):
        """
        dim: input dimension
        context_dim: context dimension
        num_layers: depth or number of AffineCoupling blocks
        hidden_dim: hidden dimension (in all networks, make sure has sufficient 
        hidden dimension to cover input as well as context, separately
        num_blocks: number of residual blocks of each AffineCoupling block
        cov_xdim: extra dimension of lowrank covariance model
        """
        super().__init__()
        self.dim = dim

        # Shared MLP to embed the real-valued context vector
        # do not use LayerNorm() at end
        self.context_net = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Conditional base distribution: input is embedded context
        self.basedist_net=BaseDist(dim, hidden_dim, hidden_dim, cov_xdim=cov_xdim)

        self.layers = nn.ModuleList([
            ConditionalAffineCoupling(dim, hidden_dim, hidden_dim, num_blocks)
            for _ in range(num_layers)
        ])

        # structured permutations, seeded independently of global RNG
        perm_seed=0
        gen = torch.Generator().manual_seed(perm_seed)
        for i in range(num_layers):
            perm = _swap_halves_perm(dim,gen)
            self.register_buffer(f"perm_{i}", perm)
            self.register_buffer(f"inv_perm_{i}", torch.argsort(perm))

        self.eps=1e-6
        self.checkpoint_file='basedist.model'
        # undo the overall permutation at the output, so z comes out in the same
        # order as x (z[:, j] corresponds to x[:, j]); log-determinant is 0
        cum = torch.arange(dim)
        for i in range(num_layers):
            cum = cum[getattr(self, f"perm_{i}")]
        self.register_buffer("out_order", torch.argsort(cum))
        self.register_buffer("inv_out_order", cum)


    def forward(self, x, context):
        """
        Only used for model visualization
        """
        ctx_embed = self.context_net(context)
        z = x
        total_log_det = 0.0

        for i, layer in enumerate(self.layers):
            z, log_det = layer(z, ctx_embed)
            total_log_det = total_log_det + log_det
            z = z[:, getattr(self, f"perm_{i}")]
        z = z[:, self.out_order]
        return z

    def log_prob(self, x, context):
        ctx_embed = self.context_net(context)
        z = x
        total_log_det = 0.0

        for i, layer in enumerate(self.layers):
            z, log_det = layer(z, ctx_embed)
            total_log_det = total_log_det + log_det
            z = z[:, getattr(self, f"perm_{i}")]
        z = z[:, self.out_order]

        #mu,logsigma=self.basedist_net(ctx_embed)
        #base_dist = torch.distributions.Independent(torch.distributions.Normal(mu, logsigma.exp()+self.eps),reinterpreted_batch_ndims=1)
        base_dist = self.basedist_net(ctx_embed)
        log_pz = base_dist.log_prob(z)
        return z, log_pz + total_log_det

    @torch.no_grad()
    def sample(self, context, num_samples=1):
        """
        If num_samples > 1, draws multiple x samples per context vector.
        Returns shape: (batch_size, dim) if num_samples == 1,
                       else (batch_size, num_samples, dim).
        """
        batch_size = context.shape[0]
        if num_samples > 1:
            context = context.unsqueeze(1).expand(-1, num_samples, -1).reshape(-1, context.shape[-1])

        ctx_embed = self.context_net(context)
        #mu,logsigma=self.basedist_net(ctx_embed)
        #base_dist = torch.distributions.Independent(torch.distributions.Normal(mu, logsigma.exp()+self.eps),reinterpreted_batch_ndims=1)
        base_dist = self.basedist_net(ctx_embed)
        z = base_dist.sample()
        z = z[:, self.inv_out_order]

        for i in reversed(range(len(self.layers))):
            z = z[:, getattr(self, f"inv_perm_{i}")]
            z = self.layers[i].inverse(z, ctx_embed)

        if num_samples > 1:
            z = z.view(batch_size, num_samples, self.dim)
        return z

    def save_checkpoint(self,filename=None):
        """Save model to checkpoint file
        """
        if filename is None:
           torch.save(self.state_dict(), self.checkpoint_file)
        else:
           torch.save(self.state_dict(), filename)

    def load_checkpoint(self,filename=None):
        """Load model from checkpoint file
        """
        if filename is None:
           self.load_state_dict(torch.load(self.checkpoint_file))
        else:
           self.load_state_dict(torch.load(filename))


if 0:
  # Dimensions
  x_dim = 6
  c_dim = 3
  batch_size = 32

  flow = ConditionalFlow(dim=x_dim, context_dim=c_dim, num_layers=4, cov_xdim=1)
  optimizer = torch.optim.Adam(flow.parameters(), lr=1e-3)

  # Dummy data
  x_batch = torch.randn(batch_size, x_dim)
  c_batch = torch.randn(batch_size, c_dim)

  # Training step (Maximize log-likelihood -> Minimize negative log-likelihood)
  optimizer.zero_grad()
  xtilde, log_prob = flow.log_prob(x_batch, c_batch)
  loss =-log_prob.mean()
  loss.backward()
  optimizer.step()

  # Sampling conditioned on new context
  n_batch=4
  new_context = torch.randn(n_batch, c_dim)
  generated_x = flow.sample(new_context)  # Shape: (n_batch, x_dim)
  print(flow)
  print(f'parameters {sum(p.numel() for p in flow.parameters()) / 1e6:.1f}M')
