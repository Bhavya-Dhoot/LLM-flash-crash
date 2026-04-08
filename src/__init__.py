"""
src — Core simulation modules for the CAT Flash Crash Study.

Modules:
    lob      : Continuous double-auction Limit Order Book engine
    agents   : LLM, Zero-Intelligence, and Human-Proxy agent implementations
    abm      : Mesa-based Agent-Based Model orchestrator
    hawkes   : Hawkes process MLE estimator for branching ratio computation
    metrics  : Systemic risk metrics (Kyle's λ, absorption ratio, drawdown)
    stress   : Fat-finger and news-shock stress injectors

Reference:
    Dhoot, B. & Parthiban, K. (2025). "Do Homogeneous LLM Agents Create
    Flash Crashes?" Financial Innovation.

Institution:
    School of Computer Science and Engineering,
    Vellore Institute of Technology, Vellore, India
"""
