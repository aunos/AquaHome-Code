from experiment import dbn, baseline, advice, optimize, greedy


def demo(name, readings, contexts, capacity):
    result, probabilities = dbn(readings, contexts)

    print("\n---", name, "---")
    print("Meter readings:", readings)
    print("Baseline prediction:", baseline(readings))
    print("DBN prediction:", result)
    print(f"Leak probability: {probabilities[2] * 100:.2f} %")
    print("Recommendation:", advice(result))

    greedy_plan = greedy(capacity)
    csp_plan = optimize(capacity)

    print("Greedy water usage:", sum(x[1] for x in greedy_plan), "L")
    print("CSP water usage:", sum(x[1] for x in csp_plan), "L")


if __name__ == "__main__":
    # L1: the same overnight leak with complete and incomplete observations.
    demo("Normal Case", [3, 4, 3], [0, 0, 0], [80, 80, 70])
    demo("Difficult Case", [3, None, 3], [0, None, None], [80, 80, 70])
