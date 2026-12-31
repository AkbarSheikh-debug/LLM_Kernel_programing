# Lecture 11, Demo 1: the six collective operations, with four pretend GPUs
# Run: python 01_collectives.py     (no GPU needed)
# Every list entry is one GPU. The functions are slow, but easy to read.


def broadcast(gpus, root=0):
    return [list(gpus[root]) for _ in gpus]


def gather(gpus, root=0):
    everything = [x for data in gpus for x in data]
    return [everything if g == root else data for g, data in enumerate(gpus)]


def reduce(gpus, root=0):
    total = [sum(column) for column in zip(*gpus)]
    return [total if g == root else data for g, data in enumerate(gpus)]


def all_reduce(gpus):
    total = [sum(column) for column in zip(*gpus)]
    return [list(total) for _ in gpus]


def reduce_scatter(gpus):
    total = [sum(column) for column in zip(*gpus)]
    n = len(total) // len(gpus)
    return [total[g * n:(g + 1) * n] for g in range(len(gpus))]


def all_gather(gpus):
    everything = [x for data in gpus for x in data]
    return [list(everything) for _ in gpus]


def show(name, before, after):
    print(name)
    for g, (b, a) in enumerate(zip(before, after)):
        print(f"   GPU {g}:  {str(b):24s} ->  {a}")


show("Broadcast: one GPU gives its data to everybody", [[10, 20], [], [], []], broadcast([[10, 20], [], [], []]))
letters = [["A"], ["B"], ["C"], ["D"]]
show("Gather: collect everything on one GPU", letters, gather(letters))
show("AllGather: collect everything on every GPU", letters, all_gather(letters))
numbers = [[1], [2], [3], [4]]
show("Reduce: add up, the result goes to one GPU", numbers, reduce(numbers))
show("AllReduce: add up, everybody gets the result", numbers, all_reduce(numbers))
table = [[1, 2, 3, 4], [10, 20, 30, 40], [100, 200, 300, 400], [1000, 2000, 3000, 4000]]
show("ReduceScatter: add up, everybody gets one part", table, reduce_scatter(table))

same = all_gather(reduce_scatter(table)) == all_reduce(table)
print("\nReduceScatter + AllGather = AllReduce ?", "PASS" if same else "MISMATCH")
