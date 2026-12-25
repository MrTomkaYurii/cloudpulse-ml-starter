"""Lecture 05 Live Demo: Little's Law L = lambda * W demonstration."""
def main() -> None:
    for backend, lam, w_p95 in [("SQLite (Write Lock)", 31.2, 2.065), ("PostgreSQL (MVCC)", 128.2, 0.415)]:
        print(f"{backend:22s} | RPS={lam:6.1f} | W_avg(L=50)={50/lam:.3f}s | Client P95={w_p95:.3f}s")

if __name__ == "__main__":
    main()
