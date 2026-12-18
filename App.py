"""
CampusLend - Peer-to-peer micro-lending for university students (Pakistan).

Assignment 4 prototype | Financial Innovation and Technology
Fintech model: Peer-to-Peer (P2P) lending.

EDUCATIONAL PROTOTYPE ONLY. All data is simulated. Not financial advice and
not a licensed lending service.
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 1. CONSTANTS AND ASSUMPTIONS
# ----------------------------------------------------------------------------
PLATFORM_NAME = "CampusLend"
TAGLINE = "Students lending to students, built on trust."

# Risk grades: minimum Trust Score, interest premium (% p.a.), probability of
# default (PD) and maximum loan size (PKR). These are assumed values.
GRADES = {
    "A": {"min_score": 80, "premium": 2.0, "pd": 0.02, "max_loan": 50_000},
    "B": {"min_score": 65, "premium": 4.0, "pd": 0.04, "max_loan": 35_000},
    "C": {"min_score": 50, "premium": 7.0, "pd": 0.07, "max_loan": 20_000},
    "D": {"min_score": 35, "premium": 10.0, "pd": 0.12, "max_loan": 10_000},
    "E": {"min_score": 0, "premium": None, "pd": 0.25, "max_loan": 0},  # declined
}
LOSS_GIVEN_DEFAULT = 0.60  # share of principal a lender loses if a loan defaults


# ----------------------------------------------------------------------------
# 2. FINANCIAL LOGIC (pure functions, easy to test)
# ----------------------------------------------------------------------------
def monthly_payment(principal: float, annual_rate_pct: float, months: int) -> float:
    """Equal monthly instalment (EMI) on a reducing-balance loan."""
    if months <= 0:
        return 0.0
    r = annual_rate_pct / 100 / 12
    if r == 0:
        return principal / months
    return principal * r / (1 - (1 + r) ** -months)


def amortisation_schedule(principal: float, annual_rate_pct: float, months: int) -> pd.DataFrame:
    """Month-by-month repayment table."""
    emi = monthly_payment(principal, annual_rate_pct, months)
    r = annual_rate_pct / 100 / 12
    balance, rows = principal, []
    for m in range(1, months + 1):
        interest = balance * r
        principal_paid = emi - interest
        closing = max(balance - principal_paid, 0.0)
        rows.append([m, balance, emi, interest, principal_paid, closing])
        balance = closing
    return pd.DataFrame(
        rows,
        columns=["Month", "Opening balance", "Instalment", "Interest", "Principal", "Closing balance"],
    )


def trust_score(monthly_income, monthly_obligations, on_time, late, vouchers, cgpa, semesters_left):
    """
    Campus Trust Score (0-100), an alternative credit score built from simple,
    consent-based signals. Returns (score, breakdown dictionary).
    """
    # Affordability (30 pts): lower obligations-to-income ratio is better.
    if monthly_income <= 0:
        affordability = 0.0
    else:
        ratio = monthly_obligations / monthly_income
        affordability = 30 * max(0.0, 1 - ratio / 0.6)

    # Repayment history (30 pts): neutral 15 pts if there is no history yet.
    total = on_time + late
    history = 15.0 if total == 0 else 30 * on_time / total

    # Academic stability (20 pts): CGPA (12 pts) + time left in degree (8 pts).
    academic = (cgpa / 4.0) * 12 + (min(semesters_left, 8) / 8) * 8

    # Peer vouching (20 pts): up to 4 vouchers count.
    vouching = (min(vouchers, 4) / 4) * 20

    parts = {
        "Affordability (30)": affordability,
        "Repayment history (30)": history,
        "Academic stability (20)": academic,
        "Peer vouching (20)": vouching,
    }
    return round(sum(parts.values()), 1), parts


def grade_from_score(score: float) -> str:
    """Map a Trust Score to a risk grade A-E."""
    for grade, info in GRADES.items():
        if score >= info["min_score"]:
            return grade
    return "E"


def borrower_rate(grade: str, base_rate: float):
    """Annual interest rate (%) for a grade, or None if the grade is declined."""
    premium = GRADES[grade]["premium"]
    return None if premium is None else base_rate + premium


def loan_revenue(principal, rate, months, origination_pct, lender_fee_pct, default_rate=0.0):
    """
    Platform revenue for one loan.
    - Origination fee: charged to the borrower on the principal.
    - Lender service fee: charged on interest actually received by the lender,
      so it is reduced by the share of loans that default.
    """
    schedule = amortisation_schedule(principal, rate, months)
    total_interest = schedule["Interest"].sum()
    origination = principal * origination_pct / 100
    lender_fee = total_interest * lender_fee_pct / 100 * (1 - default_rate)
    return {
        "total_interest": total_interest,
        "origination": origination,
        "lender_fee": lender_fee,
        "revenue": origination + lender_fee,
    }


def simulate_lender_returns(amount, n_loans, pd_default, rate, months, lender_fee_pct, trials=3000, seed=42):
    """
    Monte Carlo simulation of a lender's return (% of amount lent).
    The lender splits the amount equally across n_loans borrowers.
    """
    rng = np.random.default_rng(seed)
    per_loan = amount / n_loans
    interest = amortisation_schedule(per_loan, rate, months)["Interest"].sum()
    net_interest = interest * (1 - lender_fee_pct / 100)
    defaults = rng.random((trials, n_loans)) < pd_default
    gain = np.where(defaults, -per_loan * LOSS_GIVEN_DEFAULT, net_interest)
    return gain.sum(axis=1) / amount * 100


def revenue_projection(months, start_loans, growth_pct, avg_loan, tenor, rate, orig_pct,
                       lender_pct, default_rate, var_cost, fixed_cost):
    """12-month (or longer) revenue, cost and profit projection."""
    per_loan = loan_revenue(avg_loan, rate, tenor, orig_pct, lender_pct, default_rate)["revenue"]
    rows, loans, cumulative = [], float(start_loans), 0.0
    for m in range(1, months + 1):
        revenue = loans * per_loan
        costs = loans * var_cost + fixed_cost
        profit = revenue - costs
        cumulative += profit
        rows.append([m, round(loans), revenue, costs, profit, cumulative])
        loans *= 1 + growth_pct / 100
    cols = ["Month", "Loans", "Revenue", "Costs", "Profit", "Cumulative profit"]
    return pd.DataFrame(rows, columns=cols), per_loan


# ----------------------------------------------------------------------------
# 3. SIMULATED DATA (no real personal data is used)
# ----------------------------------------------------------------------------
@st.cache_data
def make_sample_loans(n=300, seed=7) -> pd.DataFrame:
    """Create a simulated loan book with random scores, grades and outcomes."""
    rng = np.random.default_rng(seed)
    scores = np.clip(rng.normal(60, 16, n), 5, 98).round(1)
    grades = [grade_from_score(s) for s in scores]
    purposes = ["Books and stationery", "Semester fee gap", "Laptop repair",
                "Transport", "Emergency", "Project materials"]
    rows = []
    for i in range(n):
        g = grades[i]
        max_loan = GRADES[g]["max_loan"] or 5_000
        amount = int(rng.integers(2, max(3, max_loan // 2_500 + 1))) * 2_500
        status = rng.choice(["Repaid", "Active", "Defaulted"],
                            p=[0.62 - GRADES[g]["pd"], 0.38, GRADES[g]["pd"]])
        rows.append([f"L{i + 1:04d}", scores[i], g, amount, int(rng.choice([2, 3, 4, 6])),
                     rng.choice(purposes), status])
    return pd.DataFrame(rows, columns=["Loan ID", "Trust Score", "Grade", "Amount (PKR)",
                                       "Tenor (months)", "Purpose", "Status"])


def pkr(value: float) -> str:
    """Format a number as Pakistani rupees."""
    return f"PKR {value:,.0f}"


# ----------------------------------------------------------------------------
# 4. PAGE SECTIONS
# ----------------------------------------------------------------------------
def section_about():
    st.header(f"About {PLATFORM_NAME}")
    st.write(
        f"**{PLATFORM_NAME}** is a peer-to-peer (P2P) lending platform for verified university "
        "students and alumni in Pakistan. Students who need a small, short-term loan "
        "(PKR 5,000 to 50,000) borrow directly from other students, alumni and young earners, "
        "instead of relying on informal loans or high-cost apps."
    )
    st.write(
        "Its original feature is the **Campus Trust Score**, an alternative credit score based on "
        "affordability, repayment history, academic stability and peer vouching, so students with "
        "no bank credit history can still be assessed fairly."
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Loan size", "PKR 5k - 50k")
    col2.metric("Tenor", "1 - 6 months")
    col3.metric("Model", "P2P lending")
    st.markdown(
        "**How to use this prototype:** 1) *Borrower* - check a Trust Score and repayment plan. "
        "2) *Lender* - see how diversification changes risk. 3) *Platform Revenue* - see how "
        "CampusLend earns money. 4) *Sample Data* - explore a simulated loan book."
    )


def section_borrower(base_rate, orig_pct):
    st.header("Borrower: Trust Score and repayment plan")
    left, right = st.columns(2)
    with left:
        income = st.number_input("Monthly income / allowance (PKR)", 0, 500_000, 25_000, 1_000)
        obligations = st.number_input("Existing monthly obligations (PKR)", 0, 500_000, 5_000, 500)
        on_time = st.number_input("On-time repayments so far", 0, 100, 3)
        late = st.number_input("Late repayments so far", 0, 100, 0)
    with right:
        vouchers = st.slider("Peer vouchers (verified students who vouch for you)", 0, 6, 2)
        cgpa = st.slider("CGPA (0 - 4)", 0.0, 4.0, 3.0, 0.1)
        semesters_left = st.slider("Semesters left in degree", 0, 8, 4)
    st.divider()

    score, parts = trust_score(income, obligations, on_time, late, vouchers, cgpa, semesters_left)
    grade = grade_from_score(score)
    rate = borrower_rate(grade, base_rate)

    c1, c2, c3 = st.columns(3)
    c1.metric("Trust Score", f"{score} / 100")
    c2.metric("Risk grade", grade)
    c3.metric("Interest rate", "Declined" if rate is None else f"{rate:.1f}% p.a.")

    st.bar_chart(pd.Series(parts, name="Points"))

    if rate is None:
        st.error("This profile is declined for now. Improve affordability, repayment history or vouching.")
        return

    max_loan = GRADES[grade]["max_loan"]
    amount = st.slider("Loan amount (PKR)", 2_500, max_loan, min(10_000, max_loan), 2_500)
    months = st.slider("Repayment period (months)", 1, 6, 3)
    emi = monthly_payment(amount, rate, months)
    schedule = amortisation_schedule(amount, rate, months)
    fee = amount * orig_pct / 100

    d1, d2, d3 = st.columns(3)
    d1.metric("Monthly instalment", pkr(emi))
    d2.metric("Total interest", pkr(schedule["Interest"].sum()))
    d3.metric("Origination fee", pkr(fee))
    if emi > 0.4 * max(income - obligations, 1):
        st.warning("The instalment is above 40% of your free monthly income - consider a smaller loan.")

    st.dataframe(schedule.round(0), use_container_width=True, hide_index=True)


def section_lender(base_rate, lender_pct):
    st.header("Lender: return and risk simulator")
    st.caption("Shows why lenders should spread money across many borrowers.")
    c1, c2 = st.columns(2)
    with c1:
        amount = st.number_input("Amount to lend (PKR)", 10_000, 1_000_000, 100_000, 10_000)
        n_loans = st.slider("Number of borrowers (diversification)", 2, 50, 20)
    with c2:
        grade = st.selectbox("Borrower grade", ["A", "B", "C", "D"], index=1)
        months = st.slider("Loan tenor (months)", 1, 6, 4, key="lender_tenor")

    rate = borrower_rate(grade, base_rate)
    one = simulate_lender_returns(amount, 1, GRADES[grade]["pd"], rate, months, lender_pct)
    many = simulate_lender_returns(amount, n_loans, GRADES[grade]["pd"], rate, months, lender_pct)

    m1, m2, m3 = st.columns(3)
    m1.metric("Expected return (per loan period)", f"{many.mean():.2f}%")
    m2.metric("Worst 5% outcome (diversified)", f"{np.percentile(many, 5):.2f}%")
    m3.metric("Chance of losing money", f"{(many < 0).mean() * 100:.1f}%",
              delta=f"{(one < 0).mean() * 100:.1f}% if 1 loan only", delta_color="off")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(one, bins=40, alpha=0.5, label="All money in 1 loan")
    ax.hist(many, bins=40, alpha=0.7, label=f"Spread over {n_loans} loans")
    ax.set_xlabel("Return over the loan period (%)")
    ax.set_ylabel("Simulated outcomes")
    ax.legend()
    st.pyplot(fig)
    st.caption(f"Assumes {GRADES[grade]['pd'] * 100:.0f}% default probability and "
               f"{LOSS_GIVEN_DEFAULT * 100:.0f}% loss if a loan defaults. Returns are not guaranteed.")


def section_revenue(base_rate, orig_pct, lender_pct):
    st.header("Platform revenue simulation")
    c1, c2 = st.columns(2)
    with c1:
        avg_loan = st.number_input("Average loan (PKR)", 5_000, 50_000, 20_000, 2_500)
        tenor = st.slider("Average tenor (months)", 1, 6, 4, key="rev_tenor")
        rate = st.slider("Average borrower rate (% p.a.)", 10.0, 30.0, float(base_rate + 4), 0.5)
        default_rate = st.slider("Default rate (%)", 0.0, 20.0, 6.0, 0.5) / 100
    with c2:
        start_loans = st.number_input("Loans in month 1", 50, 20_000, 1_500, 50)
        growth = st.slider("Monthly growth in loans (%)", 0.0, 30.0, 10.0, 0.5)
        var_cost = st.number_input("Variable cost per loan (PKR)", 0, 2_000, 250, 10,
                                   help="KYC, payment charges and support per loan")
        fixed_cost = st.number_input("Fixed monthly costs (PKR)", 0, 5_000_000, 750_000, 50_000,
                                     help="Staff, cloud, compliance, marketing")

    unit = loan_revenue(avg_loan, rate, tenor, orig_pct, lender_pct, default_rate)
    contribution = unit["revenue"] - var_cost

    st.subheader("Worked example: one loan")
    u1, u2, u3, u4 = st.columns(4)
    u1.metric("Origination fee", pkr(unit["origination"]))
    u2.metric("Lender service fee", pkr(unit["lender_fee"]))
    u3.metric("Revenue per loan", pkr(unit["revenue"]))
    u4.metric("Contribution per loan", pkr(contribution))

    if contribution <= 0:
        st.error("Contribution per loan is zero or negative, so the platform cannot break even. "
                 "Raise fees or cut costs.")
        return

    breakeven_loans = fixed_cost / contribution
    st.info(f"Break-even volume: about **{breakeven_loans:,.0f} loans per month**.")

    df, _ = revenue_projection(12, start_loans, growth, avg_loan, tenor, rate, orig_pct,
                               lender_pct, default_rate, var_cost, fixed_cost)
    st.subheader("12-month projection")
    st.line_chart(df.set_index("Month")[["Revenue", "Costs"]])
    st.dataframe(df.round(0), use_container_width=True, hide_index=True)
    profitable = df[df["Profit"] > 0]
    if profitable.empty:
        st.warning("The platform does not become profitable within 12 months under these settings.")
    else:
        st.success(f"First profitable month: month {int(profitable.iloc[0]['Month'])}.")


def section_data():
    st.header("Simulated loan book")
    st.caption("300 simulated loans. No real personal data.")
    data = make_sample_loans()
    selected = st.multiselect("Filter by grade", list(GRADES), default=list(GRADES))
    view = data[data["Grade"].isin(selected)] if selected else data.iloc[0:0]
    if view.empty:
        st.info("Select at least one grade to see data.")
        return

    k1, k2, k3 = st.columns(3)
    k1.metric("Loans shown", f"{len(view):,}")
    k2.metric("Total lent", pkr(view["Amount (PKR)"].sum()))
    k3.metric("Default rate", f"{(view['Status'] == 'Defaulted').mean() * 100:.1f}%")

    by_grade = view.groupby("Grade")["Status"].apply(lambda s: (s == "Defaulted").mean() * 100)
    st.subheader("Default rate by grade (%)")
    st.bar_chart(by_grade)
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("Download CSV", view.to_csv(index=False), "campuslend_sample_loans.csv", "text/csv")


# ----------------------------------------------------------------------------
# 5. MAIN APP
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title=PLATFORM_NAME, page_icon="🎓", layout="wide")
    st.title(f"🎓 {PLATFORM_NAME}")
    st.caption(TAGLINE)
    st.warning("**Educational prototype - not financial advice.** All figures are simulated "
               "assumptions for a university assignment. CampusLend is not a licensed lender.")

    # Sidebar: platform-wide assumptions used by every section.
    st.sidebar.header("Platform settings")
    base_rate = st.sidebar.slider("Base borrower rate (% p.a.)", 8.0, 25.0, 14.0, 0.5)
    orig_pct = st.sidebar.slider("Origination fee (% of loan)", 0.0, 5.0, 2.5, 0.1)
    lender_pct = st.sidebar.slider("Lender service fee (% of interest)", 0.0, 25.0, 10.0, 1.0)
    st.sidebar.info("Educational prototype. Not financial advice.")

    tabs = st.tabs(["🏠 About", "🎓 Borrower", "💼 Lender", "💰 Platform Revenue", "📊 Sample Data"])
    with tabs[0]:
        section_about()
    with tabs[1]:
        section_borrower(base_rate, orig_pct)
    with tabs[2]:
        section_lender(base_rate, lender_pct)
    with tabs[3]:
        section_revenue(base_rate, orig_pct, lender_pct)
    with tabs[4]:
        section_data()


if __name__ == "__main__":
    main()
