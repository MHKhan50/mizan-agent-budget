# MİZAN: token budgets for agents, and fair shares of one budget between many agents

[![tests](https://github.com/MHKhan50/mizan-agent-budget/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/mizan-agent-budget/actions/workflows/tests.yml)

*Mizan* is the balance scale (*meezan* in Urdu). MİZAN does two jobs for agent systems:

1. **One agent, one budget.** Every model call is checked before it is sent. As the budget runs down, the agent
   steps from full answers to concise ones, then to a summary, then stops and asks a person, instead of failing at
   the limit. A call that would overrun the hard limit is refused before it is made.
2. **Many agents, one budget.** A planner, researchers, a writer and a checker share one token (or GPU, or API-call)
   budget. MİZAN decides who gets how much, under a rule you choose, and the study below shows what each rule costs.

## Running it in front of real agents

```bash
mizan proxy examples/mizan.json            # OpenAI-compatible endpoint at http://127.0.0.1:8792/v1
mizan budget masmatix 20                   # £20 a month; alerts at 50%, 80% and 100%
mizan spend --by agent                     # spend, success rate, cost per success, cache hits
mizan bill masmatix 2027-01 --markup 0.2   # a month's bill, with an optional service charge
mizan dashboard                            # out/dashboard.html: teams against budgets, daily spend, agents
mizan route "Refactor this function ..." --config examples/mizan.json
mizan compress chat.json --tokens 2000
```

Any tool that talks to the OpenAI API can point at the proxy: set the base URL to `http://127.0.0.1:8792/v1`, the
API key to the token the proxy prints (or `MIZAN_TOKEN`), and send the team in an `X-Team` header. Each request
then goes through the same path:

| Step | What happens |
|---|---|
| Team budget | refused with HTTP 429 when the team's monthly budget is used up |
| Cache | an identical earlier request (same model, prompt and output cap) is answered from the cache at no cost |
| Routing | the request is scored easy, medium or hard (length, code, maths, words that ask for reasoning); the cheapest model trusted with that level is tried first, and a weaker model is never a fallback for a hard request |
| Limits | per run, as well as tokens: money (£), seconds and number of calls (`Limits` in Python) |
| Checks | with a check function, an answer that fails it is recorded as a failure and the next model is tried |
| Ledger | every call by team, agent and model with tokens, cost and success, for bills and cost per success |

In Python, `Pool` shares one budget between agents by priority and takes back what each did not use, and
`compress` shortens a chat history to a token target. Adapters cover OpenAI-compatible servers (OpenAI, Groq,
Together, Mistral, vLLM, llama.cpp, LM Studio), `/v1/messages` providers and Ollama; keys come from environment
variables. Prices in `mizan.json` are yours to set from each provider's price page; local models cost nothing.

## Easy start (no terminal needed)

1. Download this repository (green **Code** button → **Download ZIP**) and unzip it, or clone it.
2. On a Mac, double-click **`start.command`** (the first time, right-click → Open, because it was downloaded).
   On Windows or Linux, run `python -m mizan.ui` after `pip install -e .`.
3. A page opens in your browser. Pick the task, choose your files, press **Run**. The result and every file it
   writes appear on the page, with download links.

The page runs only on your computer and needs the private link printed in the window; nothing is uploaded anywhere.
It is built from the command line, so it always offers exactly what the tool can do.

## Budget for one agent

```python
from mizan import Budget, Price
from mizan.adapter import BudgetedChat

budget = Budget(limit=50_000, max_output=900, price=Price(input_per_m=0.0, output_per_m=0.0))  # local model: £0
chat = BudgetedChat(ollama_client, budget, agent="writer")     # any client with chat(system, user, max_tokens=...)
reply = chat.chat("You are a careful writer.", "Draft the summary.")
print(budget.mode, budget.left, budget.ledger[-1])
```

| Share of budget left | Mode | Output cap | Instruction added to the system prompt |
|---|---|---|---|
| 40% or more | full | `max_output` | none |
| 15% to 40% | concise | a third of it | "Answer briefly: the essentials only, no examples." |
| 3% to 15% | summary | at most 200 | "Give only a one-paragraph summary of what is known so far, then stop." |
| under 3% | stop | 0 | the run ends and asks a person |

Token counts come from the client when it reports them (Ollama's `prompt_eval_count` and `eval_count`); otherwise
they are estimated (about four characters per token, two for Urdu or Arabic script). Every call goes into a ledger
with its cost in pounds.

## One budget for many agents

```bash
mizan allocate requests.json --capacity 50000 --rule maxmin
```

| Rule | What it does |
|---|---|
| `equal` | capacity / n each, capped at each request; what a small request leaves is not passed on |
| `proportional` | in proportion to what was asked for |
| `maxmin` | max-min fair ("water-filling"): small requests are met in full, the rest split evenly |
| `shortest` | smallest requests first, each in full |
| `value` | highest value per token first, each in full, after guaranteed minimums |
| `auction` | uniform-price auction: allocates like `value` when bids are honest; each winner pays the best losing bid per token |

Every rule is tested for three properties on random cases: nobody gets more than it asked for, the total never
exceeds the capacity, and if everything fits everyone gets everything.

## Study: which rule should share the budget?

`mizan study` simulates 2,000 random rounds of 8 agents for each capacity level (log-normal token needs, median about
1,100; task values that grow with length) and scores every rule. Two utility models: **all-or-nothing** (a cut-off
answer is worth nothing) and **graded** (nothing below half the need, then rising linearly to full value). Bands are
95% bootstrap intervals over rounds.

![Five allocation rules against scarcity](figures/allocation_rules.png)

At 70% of total demand:

| Rule | Value finished (all-or-nothing) | Value earned (graded) | Tasks finished | Budget on unfinished tasks | Fairness (Jain) | Agents given nothing |
|---|---|---|---|---|---|---|
| Equal split | 0.28 | 0.42 | 0.44 | 0.56 | 0.89 | 0.00 |
| Proportional to need | 0.00 | 0.40 | 0.00 | 1.00 | 1.00 | 0.00 |
| Max-min fair | 0.39 | 0.55 | 0.56 | 0.59 | 0.94 | 0.00 |
| Shortest first | 0.67 | 0.67 | 0.81 | 0.00 | 0.81 | 0.19 |
| Value per token first | 0.82 | 0.82 | 0.76 | 0.00 | 0.76 | 0.24 |

**What the numbers say**

- **Rules that look fair waste most of the budget when a cut-off answer is useless.** Proportional shares give every
  agent the same fraction of its need, so with any shortage no task finishes; this follows from the rule, not from
  the simulation. Max-min fairness finishes the small tasks but spreads the rest so thinly that 59% of the budget
  goes to tasks that cannot finish.
- **Giving whole shares by value per token finishes the most value: 0.82 against 0.39 for max-min.** The price is
  that about a quarter of the agents get nothing in a round, and value is only as honest as the agents that report
  it; the auction's pricing is there so that over-reporting costs the agent.
- **When a shorter answer still helps (graded utility), the gap narrows but the order stays:** value first 0.82,
  shortest first 0.67, max-min 0.55.
- **Shortest first finishes the most tasks (81%)** and is the rule to use when every task counts the same.

Practical reading: give an agent its full share or none, and set a guaranteed minimum for agents that must always
run (a checker, a safety filter), rather than splitting the budget evenly.

## Limits

- The study is a simulation with one need distribution and one value model; real agents can also shorten a task to
  fit, which it does not model.
- The single-agent modes (full, concise, summary, stop) save budget by design; how much answer quality they cost
  has not been measured on a real model yet.
- Token counts are estimated when the client does not report them (about four characters per token), so a budget
  can be off by roughly 10-20% for such clients.

Related: `relief-logistics-simulator` uses water-filling for aid supplies; MİZAN
applies the same family of rules to agent compute.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -q
mizan study --out results        # about 4 seconds; writes results/study.csv and allocation_rules.png
```

## Forecasts, wasteful prompts, framework adapters and budget settings

```bash
mizan forecast                         # each team's month-end spend, range, and the day the budget runs out
mizan waste system_prompt.txt --calls 50000 --price-in 2.5
mizan settings                         # a page on this computer to set budgets and alert levels
mizan savings                          # the savings benchmark below
```

- **Month-end forecast.** The daily pace is the average of the month so far and the last 7 days; the low and high
  ends of the range use each of the two on its own.
- **Wasteful prompt parts.** Repeated paragraphs and lines, pasted encoded data, long JSON examples, boilerplate and
  runs of whitespace, each with the tokens it costs; with `--calls` and `--price-in`, the cost a month.
- **LangChain and LlamaIndex.** `callbacks=[LangChainCallback(ledger, "sales", "lead-agent", price)]` records every
  call's real token counts; `record_llamaindex(ledger, team, agent, price, response)` does the same for a LlamaIndex
  response. Neither framework is imported by MİZAN.
- **Settings page.** Opens on 127.0.0.1 only, behind a one-time link, and checks every value before saving.

### Savings benchmark

![Cost per 1,000 requests under four policies](figures/savings.png)

A synthetic workload of 2,000 requests (55% easy, 30% medium, 15% hard, labelled by MİZAN's own difficulty check;
0–40% exact repeats; 5 seeds) is sent through the real `Gateway` with stand-in models priced £0.10/£0.40,
£0.60/£2.40 and £2.50/£10 per million input/output tokens. Routing never sends a hard request to a weaker model.

| Repeats | Routing only | Cache only | Routing + cache + trimmed prompt |
|---|---|---|---|
| 0% | 75.3% saved | 0.0% | 83.1% |
| 20% | 75.2% | 21.3% | 86.6% |
| 40% | 75.7% | 39.4% | 89.8% |

These are cost effects of the policies at the stand-in prices, not a measure of answer quality; the saving from
routing depends on how much of a real workload is easy. `mizan savings` writes the raw results to `results/savings.csv`.

## Calls from MUAVİN, ULAK and MİMAR

MUAVİN, ULAK and MİMAR log every local-model call (agent, model, tokens, seconds) when `MIZAN_CALLS` is set:

```bash
export MIZAN_CALLS=~/.mizan/calls.jsonl           # in the shell that runs the agents
mizan import-calls                                # reads new lines into the ledger (each line once)
mizan import-calls --price-in 0.12 --price-out 0.5  # with a cloud model's prices, in £ per million tokens
mizan spend --by agent
```

Local models cost nothing, so their cost is £0, but calls and tokens still show which agent uses the model most. Give
prices when an agent uses a paid model, so its cost counts against the team budgets.


## Use it as an MCP server

MCP (Model Context Protocol) is the open standard agents and AI apps use to find and call each other's tools.
`mizan-mcp` (or `python -m mizan.mcp_server`) starts MİZAN as an MCP server over stdio, with no extra packages:
its commands become tools that MUAVİN, other agents, or any MCP client can call. Commands that serve, send, publish
or delete are not offered, so a person still takes those steps. A client configuration looks like:

```json
{"mcpServers": {"mizan": {"command": "mizan-mcp"}}}
```

## Authors

**Muzammal Hussain** — Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom
(ORCID: 0009-0001-2570-5686).
