import torch
import torch.nn as nn

class Conv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.kernel = nn.Parameter(torch.randn((out_channels, in_channels, kernel_size, kernel_size)))

    def _convolution(self, input_slice, kernel):
        B = input_slice.shape[0]
        C_out = kernel.shape[0]
        output = torch.zeros((B, C_out), device=input_slice.device)

        for b in range(B):
            for c in range(C_out):
                conv = input_slice[b] * kernel[c]
                output[b, c] = conv.sum()

        return output

    def forward(self, x):
        B, C_in, H_in, W_in = x.shape
        C_out, _, kH, kW = self.kernel.shape
        if C_in != self.in_channels:
            raise IndexError("input channel 크기가 kernel과 맞지 않습니다.")

        H_out = (H_in + 2 * self.padding - kH) // self.stride + 1
        W_out = (W_in + 2 * self.padding - kW) // self.stride + 1

        output = torch.zeros((B, C_out, H_out, W_out), device=x.device)
        input = torch.zeros((B, C_in, H_in + 2*self.padding, W_in + 2*self.padding), device=x.device)
        input[:, :, self.padding:self.padding+H_in, self.padding:self.padding+W_in] = x


        for h in range(0, H_out):
            for w in range(0, W_out):
                input_slice = input[:, :, h*self.stride:h*self.stride+kH, w*self.stride:w*self.stride+kW]
                output[:, :, h, w] = self._convolution(input_slice, self.kernel)

        return output

class MaxPool2D:
    def __init__(self, kernel_size, stride=None):
        super().__init__()
        self.stride = stride if stride is not None else kernel_size
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C, H, W = x.shape
        H_out = (H - self.kernel_size) // self.stride + 1
        W_out = (W - self.kernel_size) // self.stride + 1

        output = torch.zeros((B, C, H_out, W_out), device=x.device)

        for h in range(H_out):
            for w in range(W_out):
                input_slice = x[:, :, h*self.stride:h*self.stride+self.kernel_size, w*self.stride:w*self.stride+self.kernel_size]
                output[:, :, h, w] = input_slice.amax(dim=(2, 3))

