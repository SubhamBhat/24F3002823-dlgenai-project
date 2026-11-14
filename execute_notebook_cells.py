import io, sys, json, base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ipynb_path = "DL-24f3002823-notebook-t32026.ipynb"
with open(ipynb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

env = {}
exec_count = 0

for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    exec_count += 1
    code_str = "".join(cell["source"])
    outputs = []
    stdout_buf = io.StringIO()

    def custom_display(obj):
        if isinstance(obj, pd.DataFrame):
            outputs.append({
                "output_type": "execute_result",
                "execution_count": exec_count,
                "data": {
                    "text/plain": obj.to_string().splitlines(keepends=True),
                    "text/html": obj.to_html().splitlines(keepends=True)
                },
                "metadata": {}
            })
        else:
            outputs.append({
                "output_type": "display_data",
                "data": {"text/plain": [repr(obj)]},
                "metadata": {}
            })

    def custom_show(*args, **kwargs):
        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            outputs.append({
                "output_type": "display_data",
                "data": {
                    "image/png": b64,
                    "text/plain": ["<Figure>"]
                },
                "metadata": {}
            })
        plt.close("all")

    env["display"] = custom_display
    plt.show = custom_show

    old_stdout = sys.stdout
    sys.stdout = stdout_buf
    try:
        exec(compile(code_str, f"<cell_{idx}>", "exec"), env)
        env["display"] = custom_display
        plt.show = custom_show
    except Exception as e:
        sys.stdout = old_stdout
        print(f"ERROR in cell {idx} (exec {exec_count}): {e}")
        raise
    finally:
        sys.stdout = old_stdout

    text_out = stdout_buf.getvalue()
    if text_out:
        outputs.insert(0, {
            "output_type": "stream",
            "name": "stdout",
            "text": text_out.splitlines(keepends=True)
        })

    cell["execution_count"] = exec_count
    cell["outputs"] = outputs
    print(f"[Cell {exec_count:02d}/19] Executed cleanly ({len(outputs)} output blocks)")

with open(ipynb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("All 19 code cells executed and saved with real outputs & plots into DL-24f3002823-notebook-t32026.ipynb!")
