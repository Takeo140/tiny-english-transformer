import torch
import pytest
from takeo_attn.model import TakeoAttention, resolve_device, ensure_fp32

def small():
    return ensure_fp32(TakeoAttention(vocab_size=81))

def test_resolve_cpu():
    assert resolve_device('cpu').type == 'cpu'
    assert resolve_device('auto').type in ('cpu', 'cuda')

def test_cuda_explicit_without_gpu():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_device('cuda')

def test_fp32_baseline():
    m = small()
    assert all(p.dtype == torch.float32 for p in m.parameters())

def test_forward_cpu():
    m = small().eval()
    with torch.no_grad():
        y = m(torch.randint(0, 81, (2, 16)), task='language')
    assert y.shape == (2, 16, 81)

@pytest.mark.skipif(not torch.cuda.is_available(), reason='no NVIDIA GPU')
def test_cpu_gpu_output_match():
    torch.manual_seed(0)
    cpu = small().eval()
    gpu = small().eval(); gpu.load_state_dict(cpu.state_dict()); gpu.to('cuda:0')
    x = torch.randint(0, 81, (2, 16))
    with torch.no_grad():
        a = cpu(x, task='language')
        b = gpu(x.to('cuda:0'), task='language').cpu()
    assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)
