"""Lecture 10 Live Demo: FinOps Break-Even RPS (Serverless vs Dedicated VM)."""
def main() -> None:
    cost_per_req = 0.000012
    serverless_fixed = 25.0
    dedicated_fixed = 165.0
    breakeven_req_mo = (dedicated_fixed - serverless_fixed) / cost_per_req
    breakeven_rps = breakeven_req_mo / (30 * 86400)
    print(f"Break-Even Volume = {breakeven_req_mo/1e6:.2f}M req/month (~{breakeven_rps:.2f} avg RPS)")

if __name__ == "__main__":
    main()
