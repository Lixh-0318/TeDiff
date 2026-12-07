def resolve_feature_dims(args):
    configs = {
        'b16': {
            'img_name': 'features/b16/image_b16',
            'pc_name': 'features/b16/pc_b16',
            'depth_name': 'features/b16/depth_b16',
            'dim': 512,
        },
        'bigG14': {
            'img_name': 'features/bigG14/image_bigG14',
            'pc_name': 'features/bigG14/pc_bigG14',
            'depth_name': 'features/bigG14/depth_bigG14',
            'dim': 1280,
        },
    }
    config = configs[args.feat_backbone]

    if args.img_feat_name is None:
        args.img_feat_name = config['img_name']
    if args.pc_feat_name is None:
        args.pc_feat_name = config['pc_name']
    if args.depth_feat_name is None:
        args.depth_feat_name = config['depth_name']

    if args.img_pre_extracted_dim is None:
        args.img_pre_extracted_dim = config['dim']
    if args.pc_pre_extracted_dim is None:
        args.pc_pre_extracted_dim = config['dim']
    if args.depth_pre_extracted_dim is None:
        args.depth_pre_extracted_dim = config['dim']
