import torch.nn.functional as F

def image_encoder_forward_train(image_encoder, x):
    """
    Trainable forward that avoids calling image_encoder.forward().
    x: [1,3,1024,1024]
    return: [1,C,Hf,Wf]
    """
    x = image_encoder.patch_embed(x)  # typically [B,Hf,Wf,C]

    if hasattr(image_encoder, "pos_embed") and image_encoder.pos_embed is not None:
        x = x + image_encoder.pos_embed

    for blk in image_encoder.blocks:
        x = blk(x)

    if hasattr(image_encoder, "neck") and image_encoder.neck is not None:
        x = image_encoder.neck(x.permute(0, 3, 1, 2))

    return x

def sam_forward_trainable(sam, image_3hw, boxes_n4, return_feat=True):
    """
    image_3hw: [3,H,W] float [0,1]
    boxes_n4:  [N,4] xyxy in original coords
    returns:
      masks_n1hw: [N,1,H,W] sigmoid
      featmap:    [C,Hf,Wf] (optional)
    """
    device = next(sam.parameters()).device
    H, W = image_3hw.shape[-2], image_3hw.shape[-1]

    image_3hw = image_3hw.to(device)
    boxes_n4 = boxes_n4.to(device).float()

    # preprocess: -> [3,1024,1024], normalized/padded like SAM expects
    x = sam.preprocess(image_3hw)     # [3,1024,1024]
    x = x.unsqueeze(0)               # [1,3,1024,1024]

    # encoder (trainable)
    image_embeddings = image_encoder_forward_train(sam.image_encoder, x)  # [1,C,Hf,Wf]
    featmap = image_embeddings[0]  # [C,Hf,Wf]

    # prompt encoder (boxes are in original image coords; SAM expects this, but internally uses original_size)
    sparse_embeddings, dense_embeddings = sam.prompt_encoder(
        points=None,
        boxes=boxes_n4,
        masks=None,
    )

    low_res_masks, _ = sam.mask_decoder(
        image_embeddings=image_embeddings,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )  # [N,1,256,256]

    masks = F.interpolate(
        low_res_masks,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    ).sigmoid()  # [N,1,H,W]

    if return_feat:
        return masks, featmap
    return masks, None
