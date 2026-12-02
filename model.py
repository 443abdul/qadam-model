import segmentation_models_pytorch as smp
def build(pretrained=True):
    return smp.Unet(encoder_name='mobilenet_v2', encoder_weights='imagenet' if pretrained else None,
                    decoder_channels=(128, 64, 48, 32, 16), classes=1, activation=None)
