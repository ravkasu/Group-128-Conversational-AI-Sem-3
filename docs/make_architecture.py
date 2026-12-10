"""Draw docs/architecture.png (Task 1b) - labels are the real files / functions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(12, 7.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 7.2); ax.axis("off")

def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=color, ec="#333", lw=1))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=9.5, weight="bold")
    ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=7.4, family="monospace")

def arrow(x1, y1, x2, y2, label="", both=False):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="<->" if both else "->", lw=1.1, color="#444"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.08, label, fontsize=7, ha="center", color="#222")

box(0.2, 5.6, 2.3, 1.4, "User interface", "cli.py: main()\n/budget /state /memory\nexperiments/drive.py", "#e8f0fe")
box(3.1, 4.3, 3.6, 2.7, "Conversation manager", "agent.py: ServiceMate\n handle() -> _handle()\n _route(): no_agent | workflow\n          | _react() | _baseline()\n _execute_pending()  (confirm gate)\n _memory_ops()  _fill_from_memory()\n _guard()  (no false success)", "#fff4e0")
box(0.2, 3.0, 2.6, 2.2, "Understanding", "nlu.py: NLU.parse()\n build_messages()\n check_and_repair()\n _fast_path()  _fallback()\ndates.py: hints()\nprompts/nlu_*.txt", "#eaf7ea")
box(7.4, 5.2, 2.2, 1.8, "LLM client", "llm.py: LLM.chat()\nollama | openai |\ngemini | mock\ncount_tokens()", "#f3e8fd")
box(9.9, 5.2, 1.9, 1.8, "LLM", "qwen2.5 / llama3.2\n(Ollama, num_ctx\n= 3000)", "#f3e8fd")
box(7.4, 2.75, 2.2, 1.65, "Token budget", "budget.py: fit()\npriority | fifo\n2600 in + 400 reply\nformat_report()", "#fde8e8")
box(3.1, 1.2, 3.6, 2.6, "Tools", "tools.py: Toolbox.call()\n validate args, ownership,\n business rules, idempotency\nsearch_cars  get_quote\ncreate/modify/cancel_reservation\nlist/get_reservation  get_policy", "#e0f7f7")
box(7.4, 0.2, 2.2, 2.1, "Database (SQLite)", "db.py: init_db()\ncustomers cars\nlocations reservations\nidempotency", "#eeeeee")
box(9.9, 0.2, 1.9, 2.1, "Long-term memory", "memory.py:\nLongTermMemory\n memory_facts\n episodes\n session_summaries", "#eeeeee")
box(9.9, 2.7, 1.9, 2.0, "Conv. state", "state.py:\nConversationState\nstate/<cust>.json\n(saved each step)", "#eeeeee")
box(0.2, 0.2, 2.6, 2.4, "Short-term memory", "memory.py:\nShortTermMemory\n window | summary_window\nprompts/summary.txt", "#eeeeee")
box(3.1, 0.05, 3.6, 0.95, "Log", "logger.py: log() -> logs/servicemate.jsonl (redacted)", "#f7f7d0")

arrow(2.5, 6.3, 3.1, 6.0, "message / reply", both=True)
def poly(pts, label="", lx=None, ly=None):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color="#444", lw=1.1)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="->", lw=1.1, color="#444"))
    if label:
        ax.text(lx if lx is not None else xs[1], ly if ly is not None else ys[1] + 0.08, label, fontsize=7, color="#222")

arrow(3.1, 4.9, 2.8, 4.5, "parse()")
arrow(6.7, 6.2, 7.4, 6.2, "chat()")
arrow(9.6, 6.1, 9.9, 6.1, "", both=True)
arrow(6.7, 5.0, 7.4, 4.0, "fit()")
arrow(4.9, 4.3, 4.9, 3.8, "call()")
arrow(6.7, 2.0, 7.4, 1.5, "SQL")
poly([(6.7, 4.55), (9.9, 4.55)], "save()/load() every step", lx=7.6, ly=4.6)
poly([(6.7, 4.4), (7.2, 4.4), (7.2, 2.5), (10.85, 2.5), (10.85, 2.3)], "remember / forget / retrieve", lx=7.7, ly=2.55)
poly([(3.1, 4.35), (2.95, 4.35), (2.95, 1.4), (2.8, 1.4)], "add()/render()", lx=1.9, ly=2.75)
ax.set_title("ServiceMate (V21 car rental) - architecture, labelled with code names", fontsize=11)
fig.tight_layout()
fig.savefig(__file__.replace("make_architecture.py", "architecture.png"), dpi=160)
print("ok")
