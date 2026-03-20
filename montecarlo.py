import numpy as np

# ── SEED & RUNS ──────────────────────────────────────────────────────
np.random.seed(42)
N = 10_000
YEARS = 5

# ── BUY: Hybrid Sedan ───────────────────────────────────────────────
BUY_DOWN        = 4_000
BUY_LOAN_MO     = 382       # $22,000 financed @ 6.5% / 60mo
BUY_INSURANCE   = 150       # base/mo, metro worst-case
BUY_MAINT_YR    = 800       # annual maintenance
BUY_RESALE_MU   = 13_500    # mean resale value at end of Yr 5
BUY_RESALE_SD   = 1_500     # std dev on resale

# ── LEASE ────────────────────────────────────────────────────────────
LEASE_DOWN_YR1  = 2_500     # cap cost reduction Yr 1
LEASE_DOWN_YR4  = 2_500     # second lease down payment Yr 4
LEASE_MO        = 350       # monthly lease payment
LEASE_INSURANCE = 175       # full coverage required, base/mo

# ── RIDESHARE + PUBLIC TRANSIT ───────────────────────────────────────
RIDE_BASE_MO    = 380       # Yr 1 baseline monthly cost

# ── OPPORTUNITY COST RATE ────────────────────────────────────────────
OPP_RATE        = 0.05      # 5%/yr — capital not deployed

# ── RANDOM VARIABLES ─────────────────────────────────────────────────
# Rideshare escalation: uniform [0%, 20%] per year (base +10% ± 10%)
ride_escalation = np.random.uniform(0.00, 0.20, (N, YEARS))

# Insurance annual increase: normal μ=3%, σ=1%, floored at 0%
ins_shock = np.clip(np.random.normal(0.03, 0.01, (N, YEARS)), 0, None)

# Resale value: normal μ=$13,500, σ=$1,500, clipped [$8k, $20k]
resale_vals = np.clip(np.random.normal(BUY_RESALE_MU, BUY_RESALE_SD, N), 8_000, 20_000)

# ── SIMULATION ───────────────────────────────────────────────────────
buy_totals   = np.zeros(N)
lease_totals = np.zeros(N)
ride_totals  = np.zeros(N)

buy_opp      = np.zeros(N)
lease_opp    = np.zeros(N)

for i in range(N):

    # ── BUY ──────────────────────────────────────────────────────────
    buy_cost = BUY_DOWN
    ins = BUY_INSURANCE
    for yr in range(YEARS):
        buy_cost += (BUY_LOAN_MO + ins) * 12 + BUY_MAINT_YR
        ins *= (1 + ins_shock[i, yr])
    buy_cost -= resale_vals[i]

    # Opportunity cost on down payment ($4,000 locked up for 5 years)
    buy_opp[i] = BUY_DOWN * ((1 + OPP_RATE) ** YEARS - 1)
    buy_totals[i] = buy_cost + buy_opp[i]

    # ── LEASE ─────────────────────────────────────────────────────────
    lease_cost = LEASE_DOWN_YR1
    ins = LEASE_INSURANCE
    for yr in range(YEARS):
        if yr == 3:
            lease_cost += LEASE_DOWN_YR4
        lease_cost += (LEASE_MO + ins) * 12
        ins *= (1 + ins_shock[i, yr])

    # Opportunity cost on both down payments
    lease_opp[i] = (
        LEASE_DOWN_YR1 * ((1 + OPP_RATE) ** YEARS - 1) +
        LEASE_DOWN_YR4 * ((1 + OPP_RATE) ** (YEARS - 3) - 1)
    )
    lease_totals[i] = lease_cost + lease_opp[i]

    # ── RIDESHARE ─────────────────────────────────────────────────────
    ride_cost = 0
    mo_cost = RIDE_BASE_MO
    for yr in range(YEARS):
        ride_cost += mo_cost * 12
        mo_cost *= (1 + ride_escalation[i, yr])
    ride_totals[i] = ride_cost  # no down payment → no opportunity cost

# ── WIN PROBABILITIES ────────────────────────────────────────────────
ride_wins  = np.sum((ride_totals < buy_totals) & (ride_totals < lease_totals))
buy_wins   = np.sum((buy_totals < ride_totals) & (buy_totals < lease_totals))
lease_wins = np.sum((lease_totals < buy_totals) & (lease_totals < ride_totals))

print("=== WIN PROBABILITIES (10,000 simulations) ===")
print(f"Rideshare + Transit : {ride_wins/N*100:.1f}%")
print(f"Buy Hybrid          : {buy_wins/N*100:.1f}%")
print(f"Lease               : {lease_wins/N*100:.1f}%")

print("\n=== MEDIAN 5-YEAR NET COSTS (incl. opportunity cost) ===")
print(f"Rideshare + Transit : ${np.median(ride_totals):,.0f}")
print(f"Buy Hybrid          : ${np.median(buy_totals):,.0f}")
print(f"Lease               : ${np.median(lease_totals):,.0f}")

print("\n=== 5th / 95th PERCENTILE RANGES ===")
for label, arr in [("Rideshare", ride_totals), ("Buy", buy_totals), ("Lease", lease_totals)]:
    p5, p95 = np.percentile(arr, [5, 95])
    print(f"{label:12s}: ${p5:,.0f} – ${p95:,.0f}")

print("\n=== WORST CASE (95th percentile cost) ===")
for label, arr in [("Rideshare", ride_totals), ("Buy", buy_totals), ("Lease", lease_totals)]:
    print(f"{label:12s}: ${np.percentile(arr, 95):,.0f}")

print("\n=== MEDIAN OPPORTUNITY COST DRAG ===")
print(f"Buy  opp cost : ${np.median(buy_opp):,.0f}")
print(f"Lease opp cost: ${np.median(lease_opp):,.0f}")
print(f"Ride  opp cost: $0 (no down payment)")
