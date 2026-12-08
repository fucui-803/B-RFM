"""Replay fixed-shape CUDA training steps without per-kernel Python dispatch."""

import numpy as np
import torch


def adam_steps(parameters, objective, timetables, callback):
    steps = len(timetables[0])
    lr = torch.tensor(.002, device=timetables[0].device)
    rates = lr.new_tensor(.0002+.0018*(1+np.cos(np.pi*np.arange(steps)/steps))/2)
    optimizer = torch.optim.Adam(parameters, lr=lr, foreach=True, capturable=True)
    points = [times[0].clone() for times in timetables]

    def update():
        optimizer.zero_grad(set_to_none=True)
        loss = objective(points)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 25.)
        optimizer.step()
        return loss

    def prepare(step):
        lr.copy_(rates[step])
        for buffer, table in zip(points, timetables):
            buffer.copy_(table[step])

    if steps < 3:
        for i in range(steps):
            prepare(i)
            callback("adam", i+1, update())
        return
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(2):
            prepare(i)
            loss = update()
            if i == 0:
                callback("adam", 1, loss)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
        loss = update()
    for i in range(2, steps):
        prepare(i)
        graph.replay()
        if (i+1) % 200 == 0 or i+1 == steps:
            callback("adam", i+1, loss)


class FixedObjective:
    def __init__(self, parameters, objective):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            loss = objective()
            loss.backward()
        torch.cuda.current_stream().wait_stream(stream)
        for p in parameters:
            p.grad = None
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
            self.loss = objective()
            self.loss.backward()
        self.parameters = parameters
        self.gradients = [p.grad for p in parameters]
        # L-BFGS needs the fixed-point value and gradients after each replay.
        if any(g is None for g in self.gradients):
            raise RuntimeError("A captured training weight has no gradient")

    def __call__(self):
        self.graph.replay()
        for parameter, gradient in zip(self.parameters, self.gradients):
            parameter.grad = gradient
        return self.loss
