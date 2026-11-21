from nanoserve.data import CharTokenizer, encode_corpus, get_batch, train_val_split
from nanoserve.train import parse_args, train


def test_tokenizer_roundtrip():
    tok = CharTokenizer.from_text("hello world")
    assert tok.decode(tok.encode("hello")) == "hello"
    assert tok.filter("hello, world!") == "hello world"
    data = encode_corpus("hello", tok)
    assert data.tolist() == tok.encode("hello")


def test_batches_are_shifted_by_one():
    data = encode_corpus("abcdefghij" * 10, CharTokenizer("abcdefghij"))
    x, y = get_batch(data, 8, 4, "cpu")
    assert (x[:, 1:] == y[:, :-1]).all()
    tr, va = train_val_split(data)
    assert len(tr) == 90 and len(va) == 10


def test_train_smoke(tmp_path, monkeypatch):
    text = "the quick brown fox jumps over the lazy dog. " * 200
    monkeypatch.setattr("nanoserve.train.shakespeare_text", lambda: text)
    args = parse_args(
        [
            "--n-layer",
            "1",
            "--n-head",
            "2",
            "--n-embd",
            "32",
            "--block-size",
            "16",
            "--batch-size",
            "8",
            "--max-iters",
            "60",
            "--eval-interval",
            "30",
            "--eval-iters",
            "4",
            "--lr",
            "3e-3",
            "--device",
            "cpu",
            "--sdpa",
            "--out",
            str(tmp_path / "m.pt"),
            "--log",
            str(tmp_path / "log.jsonl"),
            "--sample-out",
            str(tmp_path / "s.txt"),
            "--sample-chars",
            "20",
        ]
    )
    s = train(args)
    rows = (tmp_path / "log.jsonl").read_text().splitlines()
    assert len(rows) == 3
    assert s["final"]["train_loss"] < 2.5
    assert len((tmp_path / "s.txt").read_text()) == 21
