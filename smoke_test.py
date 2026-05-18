"""smoke_test.py — 20-step loss reduction check for GPT + Muon/AdamW."""
import torch
import torch.nn.functional as F

from model import GPT
from muon import make_optimizer_groups


def main() -> None:
    """Run 20 optimizer steps and assert loss decreases."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    config = {
        "n_layer": 2,
        "n_embd": 128,
        "n_head": 4,
        "n_kv_head": 4,
        "seq_len": 128,
        "vocab_size": 50257,
        "padded_vocab_size": 50304,
        "tie_embeddings": True,
        "mlp_type": "gelu",
        "pos_emb_type": "learned",
        "use_qk_norm": False,
        "dropout": 0.0,
        "gradient_checkpointing": False,
    }

    model = GPT(config).to(device)

    muon_opt, adamw_opt = make_optimizer_groups(
        model, muon_lr=0.02, adamw_lr=3e-4, weight_decay=0.1
    )

    initial_loss: float | None = None
    final_loss: float | None = None

    for step in range(20):
        muon_opt.zero_grad()
        adamw_opt.zero_grad()

        x = torch.randint(0, config["vocab_size"], (2, 128), device=device)
        y = torch.randint(0, config["vocab_size"], (2, 128), device=device)

        logits, _ = model(x)  # shape: (2, 128, 50304)
        loss = F.cross_entropy(
            logits[:, :, :50257].reshape(-1, 50257),
            y.reshape(-1),
        )

        if step == 0:
            initial_loss = loss.item()

        loss.backward()
        muon_opt.step()
        adamw_opt.step()

        final_loss = loss.item()

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss, (
        f"Loss did not decrease: initial={initial_loss:.3f}, final={final_loss:.3f}"
    )
    print(f"initial_loss={initial_loss:.3f}  final_loss={final_loss:.3f}")


if __name__ == "__main__":
    main()
