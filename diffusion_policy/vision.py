from diffusion_policy.vision_encoder import get_resnet, replace_bn_with_gn


def get_vision_encoder(name="resnet18", weights=None):
    try:
        print(f"[INFO] Will set vision_encoder to {name} and weights {weights}!")
        # construct ResNet encoder
        vision_encoder = get_resnet(name=name, weights=weights)

        # IMPORTANT!
        # replace all BatchNorm with GroupNorm to work with EMA
        # performance will tank if you forget to do this!
        vision_encoder = replace_bn_with_gn(vision_encoder)

    except Exception as E:
        print("[Exception] ", E)
        print("[INFO] Will set vision_encoder to resnet18 and weights None!")
        vision_encoder = get_resnet(name="resnet18", weights=None)
        vision_encoder = replace_bn_with_gn(vision_encoder)

    return vision_encoder
