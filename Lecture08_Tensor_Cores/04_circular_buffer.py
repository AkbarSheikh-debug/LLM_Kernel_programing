# Lecture 08, Demo 4: why three buffers are better than one
# This is a small simulation. It needs no GPU.
# Run: python 04_circular_buffer.py


def simulate(num_buffers, load_times, compute_time):
    """The producer loads tiles into buffers. The consumer multiplies them."""
    loads, computes = [], []
    for tile, load_time in enumerate(load_times):
        # Producer: wait for the last load, and until the buffer is free again
        start = loads[-1][1] if loads else 0
        if tile >= num_buffers:
            start = max(start, computes[tile - num_buffers][1])
        loads.append((start, start + load_time))

        # Consumer: wait until the data is ready, and until the last job is done
        start = max(loads[tile][1], computes[-1][1] if computes else 0)
        computes.append((start, start + compute_time))
    return loads, computes


def draw(name, jobs, num_buffers, end):
    line = ["."] * end
    for tile, (start, stop) in enumerate(jobs):
        for t in range(start, stop):
            line[t] = str(tile % num_buffers)
    print(f"  {name}  {''.join(line)}")


def show(title, load_times, compute_time, choices):
    print(title)
    for num_buffers in choices:
        loads, computes = simulate(num_buffers, load_times, compute_time)
        end = computes[-1][1]
        busy = 100 * compute_time * len(computes) / end
        print(f"{num_buffers} buffer(s): {end} steps, Tensor Cores busy {busy:.0f}% of the time")
        draw("load   ", loads, num_buffers, end)
        draw("compute", computes, num_buffers, end)
    print()


print("The number shows which buffer is used. A dot means waiting.\n")
show("Every load takes 3 steps, every multiplication takes 3 steps",
     load_times=[3] * 6, compute_time=3, choices=(1, 3))
show("Some loads are slow, some are fast",
     load_times=[2, 2, 2, 6, 2, 2, 2, 6], compute_time=3, choices=(1, 2, 3))
