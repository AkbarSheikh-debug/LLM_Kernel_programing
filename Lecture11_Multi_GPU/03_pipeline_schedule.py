# Lecture 11, Demo 3: a pipeline with four GPUs, step by step
# Run: python 03_pipeline_schedule.py     (no GPU needed)


def schedule(num_gpus, num_batches, overlap):
    """Returns the plan: plan[gpu][time] = batch, or None if the GPU waits."""
    steps = num_gpus + num_batches - 1 if overlap else num_gpus * num_batches
    plan = [[None] * steps for _ in range(num_gpus)]
    for batch in range(num_batches):
        for gpu in range(num_gpus):
            time = batch + gpu if overlap else batch * num_gpus + gpu
            plan[gpu][time] = batch
    return plan


def show(title, plan):
    steps = len(plan[0])
    busy = sum(batch is not None for row in plan for batch in row)
    print(f"{title}: {steps} steps, GPUs busy {100 * busy / (steps * len(plan)):.0f}% of the time")
    for gpu, row in enumerate(plan):
        print(f"   GPU {gpu}  " + " ".join(f"B{b}" if b is not None else ".." for b in row))


show("One batch after another", schedule(4, 4, overlap=False))
show("With overlap", schedule(4, 4, overlap=True))

print("\nMore batches make the pipeline better:")
for n in (1, 4, 16, 64):
    slow, fast = len(schedule(4, n, False)[0]), len(schedule(4, n, True)[0])
    print(f"   {n:2d} batches:  {slow:3d} steps -> {fast:2d} steps   {slow / fast:.2f}x faster")
