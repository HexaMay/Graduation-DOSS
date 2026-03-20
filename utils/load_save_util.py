# -*- coding:utf-8 -*-

import torch


def _remap_legacy_key(key):
    if key.startswith("polar_3d_generator."):
        return key.replace("polar_3d_generator.", "cylinder_3d_generator.", 1)
    if key.startswith("polar_3d_spconv_seg."):
        return key.replace("polar_3d_spconv_seg.", "cylinder_3d_spconv_seg.", 1)
    return key


def _adapt_weight_shape(value, target_tensor):
    if value.shape == target_tensor.shape:
        return value

    # spconv 1.x stores conv weights as [k1, k2, k3, in, out] while
    # spconv 2.x expects [out, k1, k2, k3, in].
    if value.ndim == 5:
        permuted = value.permute(4, 0, 1, 2, 3).contiguous()
        if permuted.shape == target_tensor.shape:
            return permuted

    return None


def load_checkpoint(model_load_path, model):
    my_model_dict = model.state_dict()
    pre_weight = torch.load(model_load_path, map_location="cpu")

    part_load = {}
    match_size = 0
    nomatch_size = 0
    for k in pre_weight.keys():
        mapped_key = _remap_legacy_key(k)
        if mapped_key not in my_model_dict:
            nomatch_size += 1
            continue

        value = _adapt_weight_shape(pre_weight[k], my_model_dict[mapped_key])
        if value is not None:
            # print("loading ", k)
            match_size += 1
            part_load[mapped_key] = value
        else:
            nomatch_size += 1

    print("matched parameter sets: {}, and no matched: {}".format(match_size, nomatch_size))

    my_model_dict.update(part_load)
    model.load_state_dict(my_model_dict)

    return model


def load_checkpoint_1b1(model_load_path, model):
    my_model_dict = model.state_dict()
    pre_weight = torch.load(model_load_path, map_location="cpu")

    part_load = {}
    match_size = 0
    nomatch_size = 0

    pre_weight_list = [*pre_weight]
    my_model_dict_list = [*my_model_dict]

    for idx in range(len(pre_weight_list)):
        key_ = _remap_legacy_key(pre_weight_list[idx])
        key_2 = my_model_dict_list[idx]
        original_key = pre_weight_list[idx]
        value_ = _adapt_weight_shape(pre_weight[original_key], my_model_dict[key_2])
        if value_ is not None:
            # print("loading ", k)
            match_size += 1
            part_load[key_2] = value_
        else:
            print(key_)
            print(key_2)
            nomatch_size += 1

    print("matched parameter sets: {}, and no matched: {}".format(match_size, nomatch_size))

    my_model_dict.update(part_load)
    model.load_state_dict(my_model_dict)

    return model
