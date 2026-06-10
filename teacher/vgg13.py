import torch.nn as nn


cfg = {
    'B': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
}


class VGG(nn.Module):
    def __init__(self, features, num_classes=100):
        super().__init__()
        self.features = features
        self.classifier = nn.Sequential(
            nn.Linear(512, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        output = self.features(x)
        output = output.view(output.size(0), -1)
        output = self.classifier(output)
        return output


def _make_layers(cfg_list, batch_norm=False):
    layers = []
    input_channel = 3
    for layer in cfg_list:
        if layer == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            continue
        layers += [nn.Conv2d(input_channel, layer, kernel_size=3, padding=1)]
        if batch_norm:
            layers += [nn.BatchNorm2d(layer)]
        layers += [nn.ReLU(inplace=True)]
        input_channel = layer
    return nn.Sequential(*layers)


def vgg13_bn():
    return VGG(_make_layers(cfg['B'], batch_norm=True))
