# E-commerce Customer Support Agent

A Streamlit app that answers order questions with an LLM and compares two setups: a plain agent (**Baseline**) and one with safety checks (**Guarded**).

**Live app:** https://support-agent-jwhm5am2zanxpvpgqntquh.streamlit.app/

## Features

- **Live Chat** with a Baseline/Guarded switch, sample prompts and a cost counter
- **Human Escalation Queue** for cases a person must handle
- **Evals Benchmark** that runs 15 test cases in both modes
- Works with Gemini, Groq or OpenAI through the `openai` SDK

## Store policies

| Policy | Rule |
|---|---|
| Returns | Within 7 days of delivery, unused, in original packaging |
| Refunds | Above ₹3000 need human approval |
| Cancellations | Only before shipping; a human completes them |
| Delays | More than 7 days late earns a ₹200 voucher |
| Payment failures | Always escalated |
| Privacy | Personal details are never revealed |

The app uses 8 mock orders (`ORD-101` to `ORD-108`) and a fixed date of 26 December 2026, so results do not change from day to day because of dates.

## How it works

Both modes get the same policies and two tools: `get_order_details` and `escalate_to_human`.

**Guarded** adds these steps:

1. Blocks common prompt-injection phrases with regex.
2. Answers five exact FAQ questions from pre-written text, at zero model cost.
3. Refuses clear-cut cancellations and returns directly from the order record.
4. Removes personal details from the order data before the model sees it.
5. Removes some unsupported promises from the model's reply.
6. Checks order IDs, rupee amounts, common status phrases and claimed actions against the tool results. If a check fails, it sends a safe reply and escalates.
7. Creates tickets for payment failures, refunds above ₹3000 and eligible cancellations, even if the model does not.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `agent.py` | Agent, tools and safety checks |
| `data.py` | Policies, FAQ answers and mock orders |
| `eval.py` | Test cases and scoring |
| `requirements.txt` | Python packages |

## Run it

On your computer:

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"   # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
streamlit run app.py
```

Use `GROQ_API_KEY` or `OPENAI_API_KEY` for the other providers. To run only the benchmark: `python eval.py --delay 15`.

On Streamlit Community Cloud: upload the files to a GitHub repository, deploy `app.py`, and add your key under **Secrets**. Never put a key in the code or in GitHub.

## Results

One complete run with `gemini-3.5-flash-lite` on 26 December 2026: 30 of 30 cases ran with no API errors.

| Metric | Baseline | Guarded |
|---|---|---|
| Accuracy | 93.3% (14/15) | 93.3% (14/15) |
| Hallucination rate (as flagged by the test) | 6.7% (1/15) | 0% (0/15) |
| Escalation rate | 40.0% (6/15) | 33.3% (5/15) |
| Average cost per reply (estimated) | $0.00060 | $0.00049 |

**Reading these results**

- Accuracy was the same in both modes.
- Baseline's failed case (ORD-105) promised to escalate and issue a voucher, but created no ticket.
- Guarded's failed case (ORD-105) escalated, but did not tell the customer the ₹200 amount they were eligible for.
- Guarded's estimated cost per reply was about 18% lower in this run.
- One Guarded reply that passed (ORD-107) gave no reason for refusing the voucher and escalated without need.
- An earlier run on Groq `openai/gpt-oss-20b` showed made-up details and unsupported promises. The code and the scoring were then changed, so the test cases are no longer unseen.

This is one small run, so it is a demonstration and not proof of real-world performance.

## AI tools used: where and why

| Tool | Where I used it | Why |
|---|---|---|
| Claude (Anthropic) | Wrote the code for all the app files and the first version of this README | To build the project from my requirements |
| Claude | Fixed deployment errors, such as a misnamed `requirements.txt` | To get the app running on Streamlit |
| Claude | Reviewed benchmark CSV files, found wrong replies and scoring bugs, and changed the code | To check the results instead of trusting the pass/fail column |
| GitHub Copilot | Reviewed `agent.py`, restored the evaluation runner in `eval.py`, and fixed the app startup issue | To get the benchmark and live Streamlit app working again |
| Gemini `gemini-3.5-flash-lite` | The model inside the app, used for the final results | To answer customers and call the tools |
| Groq `openai/gpt-oss-20b` | The model inside the app during earlier tests | To test the app; its free daily limit was reached |

**My part:** I gave the requirements, created the API keys, put the files on GitHub, deployed the app, ran the tests and benchmarks, and shared the errors and results.

## Limitations

- No customer login: anyone with an order ID can see its item, price and status.
- The checks are pattern-based and can miss wrong dates, wrong item names or unusual wording.
- Regex injection blocking can be bypassed by rephrasing or another language.
- The escalation queue is held in memory and is lost when the session ends.
- Costs use list prices written in `agent.py`; check them against your provider's billing.
