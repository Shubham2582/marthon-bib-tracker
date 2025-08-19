Plotting labels to weights\bib_detection\labels.jpg... 
optimizer: AdamW(lr=0.001, momentum=0.937) with parameter groups 81 weight(decay=0.0), 88 weight(decay=0.0005), 87 bias(decay=0.0)
Image sizes 640 train, 640 val
Using 4 dataloader workers
Logging results to weights\bib_detection
Starting training for 300 epochs...

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      1/300      3.93G      1.658      1.466      1.297         32        640: 100%|██████████| 328/328 [01:23<00:00,  3.95it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.62it/s]
                   all         58        113      0.755        0.9      0.888      0.458

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      2/300      4.01G       1.53      1.174      1.246         21        640: 100%|██████████| 328/328 [01:19<00:00,  4.12it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.98it/s]
                   all         58        113      0.824      0.788       0.89      0.449

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      3/300      4.02G      1.533      1.159      1.257         24        640: 100%|██████████| 328/328 [01:18<00:00,  4.19it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.48it/s]
                   all         58        113      0.835      0.903      0.912      0.515

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      4/300      4.01G       1.47      1.114      1.226         21        640: 100%|██████████| 328/328 [01:18<00:00,  4.19it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.48it/s]
                   all         58        113      0.756      0.779      0.809      0.454

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      5/300      4.02G      1.453      1.081      1.219         28        640: 100%|██████████| 328/328 [01:20<00:00,  4.09it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.20it/s]
                   all         58        113      0.841      0.761      0.861      0.515

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      6/300      4.02G      1.413      1.038      1.212         31        640: 100%|██████████| 328/328 [01:17<00:00,  4.23it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.71it/s]
                   all         58        113      0.825       0.75      0.848      0.515

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      7/300      4.02G      1.417      1.014      1.208         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.44it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.38it/s]
                   all         58        113       0.77      0.917      0.889      0.523

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      8/300      4.02G       1.39     0.9927      1.197         33        640: 100%|██████████| 328/328 [01:12<00:00,  4.53it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.02it/s]
                   all         58        113       0.81       0.85      0.896      0.569

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      9/300      4.02G      1.356     0.9617      1.175         25        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.14it/s]
                   all         58        113      0.749      0.818      0.822      0.516

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     10/300      4.02G      1.364     0.9486      1.177         26        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.98it/s]
                   all         58        113      0.811        0.8      0.858        0.5

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     11/300      4.02G      1.348     0.9237       1.18         33        640: 100%|██████████| 328/328 [01:14<00:00,  4.41it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.03it/s]
                   all         58        113      0.735      0.786      0.827      0.479

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     12/300      4.02G      1.328     0.9179      1.167         38        640: 100%|██████████| 328/328 [01:14<00:00,  4.42it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.20it/s]
                   all         58        113      0.795      0.876      0.903      0.603

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     13/300      4.02G       1.33      0.899      1.169         31        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.21it/s]
                   all         58        113      0.804       0.69      0.814      0.524

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     14/300      4.02G      1.322     0.8931      1.168         26        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.27it/s]
                   all         58        113      0.911      0.752      0.883       0.58

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     15/300      4.02G      1.305     0.8972       1.16         30        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.17it/s]
                   all         58        113      0.819      0.876      0.891      0.593

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     16/300      4.02G      1.301     0.8593      1.157         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.13it/s]
                   all         58        113      0.853      0.726      0.844      0.541

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     17/300      4.02G      1.316     0.8628      1.165         30        640: 100%|██████████| 328/328 [01:13<00:00,  4.45it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.25it/s]
                   all         58        113      0.804      0.894      0.913      0.615

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     18/300      4.02G      1.288      0.855      1.158         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.44it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.03it/s]
                   all         58        113      0.811      0.841      0.874      0.527

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     19/300      4.02G        1.3       0.84       1.15         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.45it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.33it/s]
                   all         58        113      0.789      0.895      0.919      0.577

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     20/300      4.02G      1.278     0.8339      1.144         34        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113      0.826      0.867      0.894      0.554

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     21/300      4.02G      1.273     0.8334      1.139         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.26it/s]
                   all         58        113      0.882      0.796      0.867       0.57

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     22/300      4.02G      1.285     0.8333      1.153         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.81it/s]
                   all         58        113       0.83      0.708      0.853      0.536

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     23/300      4.02G      1.262        0.8      1.141         21        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.10it/s]
                   all         58        113      0.838      0.876      0.881      0.581

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     24/300      4.02G      1.252     0.8035      1.138         22        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.19it/s]
                   all         58        113      0.886      0.826      0.899      0.614

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     25/300      4.02G      1.259     0.8024      1.143         27        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.19it/s]
                   all         58        113      0.806      0.773      0.824      0.578

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     26/300      4.02G      1.254     0.7878      1.136         27        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.16it/s]
                   all         58        113      0.726      0.876      0.864      0.595

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     27/300      4.02G      1.233     0.7685       1.13         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.26it/s]
                   all         58        113      0.797      0.939      0.906      0.598

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     28/300      4.02G      1.233     0.7626      1.133         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.96it/s]
                   all         58        113      0.825      0.885      0.912      0.607

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     29/300      4.02G      1.232     0.7703       1.12         31        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.27it/s]
                   all         58        113      0.796      0.867      0.886      0.603

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     30/300      4.02G       1.23     0.7562      1.129         24        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.18it/s]
                   all         58        113      0.805       0.84      0.885      0.591

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     31/300      4.02G      1.205     0.7465      1.117         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.31it/s]
                   all         58        113      0.823      0.864      0.909      0.628

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     32/300      4.02G      1.209     0.7482      1.118         23        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.17it/s]
                   all         58        113      0.815      0.818      0.849      0.579

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     33/300      4.02G      1.219     0.7578      1.123         42        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.30it/s]
                   all         58        113       0.83      0.693      0.818       0.55

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     34/300      4.02G      1.212     0.7408      1.127         24        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.16it/s]
                   all         58        113      0.808      0.867        0.9      0.586

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     35/300      4.02G      1.208     0.7195       1.12         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.34it/s]
                   all         58        113      0.793      0.885      0.898      0.586

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     36/300      4.02G      1.204     0.7451      1.123         24        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.30it/s]
                   all         58        113      0.797      0.835      0.878      0.541

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     37/300      4.02G       1.18     0.6981       1.11         31        640: 100%|██████████| 328/328 [01:16<00:00,  4.31it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.28it/s]
                   all         58        113      0.853      0.885      0.897      0.594

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     38/300      4.02G       1.19      0.736      1.113         23        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.20it/s]
                   all         58        113      0.783      0.903      0.895      0.574

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     39/300      4.02G      1.192     0.7171      1.117         27        640: 100%|██████████| 328/328 [01:13<00:00,  4.45it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113      0.817       0.85      0.888      0.571

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     40/300      4.02G      1.195     0.7211      1.117         31        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.27it/s]
                   all         58        113      0.836      0.867        0.9      0.578

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     41/300      4.02G      1.183     0.7088      1.109         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.25it/s]
                   all         58        113      0.814      0.841      0.887      0.603

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     42/300      4.02G      1.191     0.6988      1.116         33        640: 100%|██████████| 328/328 [01:14<00:00,  4.42it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.01it/s]
                   all         58        113      0.787       0.92      0.893      0.586

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     43/300      4.02G      1.176     0.7065      1.108         25        640: 100%|██████████| 328/328 [01:14<00:00,  4.41it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.15it/s]
                   all         58        113      0.886      0.893      0.902      0.586

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     44/300      4.02G      1.167     0.6999      1.107         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.18it/s]
                   all         58        113      0.735       0.92      0.872      0.594

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     45/300      4.02G      1.172     0.6893      1.108         35        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.32it/s]
                   all         58        113      0.848      0.823      0.891      0.577

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     46/300      4.02G      1.147     0.6683      1.095         25        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.30it/s]
                   all         58        113      0.841      0.795      0.868      0.552

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     47/300      4.02G       1.15     0.6855      1.099         27        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.23it/s]
                   all         58        113      0.825      0.918      0.906        0.6

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     48/300      4.04G      1.138     0.6744      1.095         39        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.21it/s]
                   all         58        113      0.788      0.903       0.89      0.602

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     49/300      4.02G      1.141     0.6796      1.096         25        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.19it/s]
                   all         58        113      0.785      0.885       0.88      0.574

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     50/300      4.02G      1.154     0.6776      1.098         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.22it/s]
                   all         58        113      0.813      0.885      0.875      0.587

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     51/300      4.02G      1.152     0.6834      1.103         36        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.02it/s]
                   all         58        113      0.794      0.956      0.918      0.611

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     52/300      4.02G      1.132     0.6623      1.096         40        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.22it/s]
                   all         58        113       0.85       0.85      0.919      0.595

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     53/300      4.02G       1.14     0.6686      1.094         23        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.15it/s]
                   all         58        113      0.864      0.858      0.894      0.596

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     54/300      4.02G      1.154     0.6699      1.098         34        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.12it/s]
                   all         58        113      0.853      0.867      0.909      0.614

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     55/300      4.02G       1.13     0.6548      1.097         30        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.28it/s]
                   all         58        113      0.771      0.866       0.87      0.572

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     56/300      4.02G      1.138     0.6547      1.093         23        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.16it/s]
                   all         58        113      0.829      0.861      0.894      0.572

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     57/300      4.04G      1.149     0.6663      1.103         31        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.01it/s]
                   all         58        113      0.817      0.831      0.853      0.568

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     58/300      4.02G      1.127      0.641      1.091         22        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.29it/s]
                   all         58        113       0.84      0.832      0.894      0.611

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     59/300      4.02G      1.129     0.6531       1.09         27        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.15it/s]
                   all         58        113      0.813      0.844      0.884      0.591

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     60/300      4.02G      1.126     0.6598      1.093         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.23it/s]
                   all         58        113      0.775      0.912      0.895      0.587

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     61/300      4.02G      1.113     0.6266      1.091         27        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.13it/s]
                   all         58        113      0.833      0.838      0.894       0.61

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     62/300      4.02G       1.12     0.6339      1.091         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.99it/s]
                   all         58        113      0.799      0.881      0.878      0.603

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     63/300      4.02G      1.112     0.6395      1.088         31        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.12it/s]
                   all         58        113      0.801      0.854      0.863      0.573

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     64/300      4.02G      1.117      0.642      1.092         30        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.08it/s]
                   all         58        113      0.845      0.788      0.874      0.582

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     65/300      4.02G      1.115     0.6395      1.089         26        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.26it/s]
                   all         58        113      0.828      0.807      0.878      0.586

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     66/300      4.02G      1.101     0.6305      1.085         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.87it/s]
                   all         58        113      0.784      0.814      0.854       0.58

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     67/300      4.02G      1.089      0.619      1.079         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.22it/s]
                   all         58        113      0.723       0.85      0.844      0.575

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     68/300      4.02G      1.097     0.6283      1.081         35        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.00it/s]
                   all         58        113      0.798      0.839      0.863      0.595

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     69/300      4.02G      1.107     0.6225      1.083         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.09it/s]
                   all         58        113      0.764      0.903      0.884      0.606

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     70/300      4.02G      1.084     0.6115      1.079         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.04it/s]
                   all         58        113      0.773      0.867      0.862       0.57

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     71/300      4.02G      1.098     0.6212      1.082         26        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.11it/s]
                   all         58        113      0.766      0.903      0.866      0.577

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     72/300      4.02G      1.094     0.6201      1.083         36        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113      0.778      0.912      0.884      0.571

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     73/300      4.02G      1.101     0.6188      1.088         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.05it/s]
                   all         58        113      0.756      0.878       0.86      0.574

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     74/300      4.02G      1.082     0.6098      1.074         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.28it/s]
                   all         58        113      0.787      0.852      0.866       0.57

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     75/300      4.02G      1.071     0.6029       1.07         32        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.25it/s]
                   all         58        113      0.775      0.824      0.853      0.573

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     76/300      4.02G      1.068     0.6034      1.076         25        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.26it/s]
                   all         58        113      0.718      0.857      0.838      0.564

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     77/300      4.02G      1.078     0.5959      1.081         24        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.00it/s]
                   all         58        113      0.766      0.812      0.846      0.588

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     78/300      4.02G      1.085     0.6111      1.071         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.10it/s]
                   all         58        113      0.824      0.827      0.853      0.576

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     79/300      4.02G      1.071     0.5812      1.074         35        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.20it/s]
                   all         58        113      0.766      0.885      0.885      0.605

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     80/300      4.02G      1.083     0.6057       1.08         24        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.29it/s]
                   all         58        113      0.809      0.864      0.886      0.582

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     81/300      4.02G      1.071     0.6031      1.079         30        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.18it/s]
                   all         58        113      0.795      0.858       0.88       0.58

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     82/300      4.02G      1.075     0.5999      1.074         32        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.43it/s]
                   all         58        113      0.835      0.788      0.857      0.578

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     83/300      4.02G      1.045      0.579      1.061         31        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.23it/s]
                   all         58        113      0.769      0.857      0.849      0.569

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     84/300      4.02G      1.067     0.5869      1.071         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.22it/s]
                   all         58        113      0.824      0.832      0.873      0.596

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     85/300      4.02G      1.052     0.5845      1.064         30        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.25it/s]
                   all         58        113      0.832      0.832      0.907      0.634

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     86/300      4.02G      1.066     0.5838      1.074         33        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.00it/s]
                   all         58        113      0.879      0.832      0.907       0.63

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     87/300      4.02G      1.059     0.5834      1.067         34        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.25it/s]
                   all         58        113      0.854      0.841      0.908      0.622

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     88/300      4.02G      1.058     0.5904      1.072         25        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113      0.837      0.841      0.897      0.613

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     89/300      4.02G      1.055     0.5794      1.065         33        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.20it/s]
                   all         58        113      0.813      0.848      0.879      0.602

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     90/300      4.02G      1.048     0.5861      1.064         34        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.32it/s]
                   all         58        113      0.821      0.853      0.896      0.632

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     91/300      4.02G      1.058     0.5798      1.066         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113       0.78      0.912      0.901      0.633

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     92/300      4.02G      1.037     0.5794      1.064         21        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.18it/s]
                   all         58        113      0.825      0.885      0.909      0.633

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     93/300      4.02G      1.039     0.5727      1.059         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.00it/s]
                   all         58        113      0.805      0.911       0.91      0.632

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     94/300      4.02G      1.043     0.5799      1.064         32        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.00it/s]
                   all         58        113      0.744      0.954      0.901      0.615

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     95/300      4.02G       1.04     0.5677       1.06         30        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.28it/s]
                   all         58        113       0.77      0.917      0.916      0.631

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     96/300      4.02G      1.043     0.5727      1.058         24        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.20it/s]
                   all         58        113      0.743      0.885      0.888      0.591

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     97/300      4.02G      1.027     0.5658      1.056         21        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113      0.793      0.832      0.897       0.62

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     98/300      4.02G      1.036     0.5671      1.061         32        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.23it/s]
                   all         58        113      0.775      0.854      0.887      0.616

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     99/300      4.02G      1.051     0.5758      1.061         22        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.28it/s]
                   all         58        113       0.78      0.841      0.892      0.623

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    100/300      4.02G      1.041     0.5765      1.059         27        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.13it/s]
                   all         58        113      0.811      0.838      0.897      0.618

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    101/300      4.02G      1.039      0.567      1.062         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113      0.801      0.867        0.9      0.623

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    102/300      4.02G       1.03     0.5649      1.055         24        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.22it/s]
                   all         58        113      0.776       0.92      0.881      0.607

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    103/300      4.02G      1.033     0.5593      1.062         27        640: 100%|██████████| 328/328 [01:13<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.26it/s]
                   all         58        113      0.812      0.877        0.9      0.618

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    104/300      4.02G      1.031     0.5629      1.059         25        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.06it/s]
                   all         58        113      0.778      0.894      0.883       0.59

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    105/300      4.02G      1.018     0.5551       1.05         30        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.33it/s]
                   all         58        113      0.795      0.876      0.876      0.603

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    106/300      4.02G      1.032     0.5627       1.06         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.89it/s]
                   all         58        113      0.758      0.894      0.877      0.603

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    107/300      4.02G      1.023     0.5548       1.05         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.18it/s]
                   all         58        113      0.778      0.899      0.897      0.625

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    108/300      4.02G       1.02     0.5492       1.05         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.29it/s]
                   all         58        113      0.778        0.9      0.901      0.626

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    109/300      4.02G       1.03     0.5664      1.066         28        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.05it/s]
                   all         58        113      0.749      0.925      0.894      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    110/300      4.02G      1.013     0.5558      1.049         34        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.23it/s]
                   all         58        113       0.81      0.866      0.888      0.614

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    111/300      4.02G     0.9995     0.5523      1.051         32        640: 100%|██████████| 328/328 [01:13<00:00,  4.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.22it/s]
                   all         58        113      0.773      0.912      0.905      0.622

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    112/300      4.02G      1.013     0.5513       1.05         29        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.28it/s]
                   all         58        113      0.803      0.912      0.902      0.619

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    113/300      4.02G      1.015     0.5478      1.054         26        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.29it/s]
                   all         58        113      0.802      0.947      0.909      0.623

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    114/300      4.02G      1.007     0.5465      1.048         31        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.26it/s]
                   all         58        113      0.811       0.92       0.91      0.629

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    115/300      4.02G     0.9954     0.5417      1.045         36        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.28it/s]
                   all         58        113      0.807      0.903      0.906      0.619

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    116/300      4.02G     0.9962     0.5479      1.043         29        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.13it/s]
                   all         58        113      0.789      0.912      0.907       0.61

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    117/300      4.02G     0.9894     0.5411      1.047         27        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.26it/s]
                   all         58        113      0.798      0.885      0.895      0.593

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    118/300      4.02G      1.011     0.5534      1.052         29        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.18it/s]
                   all         58        113      0.796      0.897      0.887      0.583

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    119/300      4.02G          1     0.5445      1.047         22        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.31it/s]
                   all         58        113      0.808      0.876      0.886      0.583

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    120/300      4.02G       1.01     0.5528      1.051         22        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.29it/s]
                   all         58        113        0.8      0.867       0.88      0.581

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    121/300      4.02G      1.005      0.544      1.041         31        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.36it/s]
                   all         58        113      0.826       0.84      0.869      0.561

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    122/300      4.02G      1.002     0.5481       1.05         31        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.18it/s]
                   all         58        113      0.808      0.841      0.866      0.568

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    123/300      4.02G      1.007     0.5473      1.054         24        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.19it/s]
                   all         58        113      0.796      0.876      0.882      0.588

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    124/300      4.02G     0.9958     0.5292      1.042         35        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113      0.807       0.85      0.894      0.602

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    125/300      4.02G     0.9872     0.5302      1.044         42        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.36it/s]
                   all         58        113      0.808      0.894        0.9      0.613

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    126/300      4.02G      1.006     0.5339      1.053         26        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.01it/s]
                   all         58        113      0.776      0.919      0.898      0.615

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    127/300      4.02G     0.9795     0.5307      1.042         26        640: 100%|██████████| 328/328 [01:12<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.28it/s]
                   all         58        113      0.794      0.919      0.897      0.608

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    128/300      4.02G     0.9814     0.5369      1.039         27        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.12it/s]
                   all         58        113      0.784      0.912      0.888      0.591

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    129/300      4.02G     0.9839     0.5322      1.039         40        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.30it/s]
                   all         58        113      0.787      0.916      0.879      0.588

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    130/300      4.02G     0.9766     0.5177      1.036         30        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.13it/s]
                   all         58        113      0.781      0.912      0.888        0.6

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    131/300      4.02G     0.9863     0.5365      1.045         30        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113      0.781      0.915      0.892      0.602

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    132/300      4.02G     0.9692      0.531      1.033         45        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.45it/s]
                   all         58        113      0.781      0.913      0.883      0.592

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    133/300      4.02G      0.967     0.5108      1.032         35        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.29it/s]
                   all         58        113      0.774       0.91       0.88      0.591

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    134/300      4.04G     0.9724     0.5237      1.035         21        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.15it/s]
                   all         58        113       0.81      0.867      0.889      0.601

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    135/300      4.02G     0.9642     0.5145      1.038         27        640: 100%|██████████| 328/328 [01:14<00:00,  4.42it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.31it/s]
                   all         58        113      0.794      0.889      0.895      0.605

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    136/300      4.02G     0.9633     0.5148      1.028         36        640: 100%|██████████| 328/328 [01:12<00:00,  4.52it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.29it/s]
                   all         58        113      0.775      0.894      0.897      0.607

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    137/300      4.02G     0.9708     0.5172      1.033         25        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113      0.838      0.822      0.894      0.603

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    138/300      4.02G     0.9542     0.5155      1.024         32        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.41it/s]
                   all         58        113      0.768      0.906      0.899      0.602

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    139/300      4.02G     0.9552     0.5163      1.028         31        640: 100%|██████████| 328/328 [01:12<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.32it/s]
                   all         58        113      0.761      0.903      0.899      0.603

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    140/300      4.02G     0.9533     0.5182      1.026         28        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.30it/s]
                   all         58        113      0.818      0.873      0.902      0.608

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    141/300      4.02G     0.9619     0.5211      1.031         27        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.04it/s]
                   all         58        113      0.784      0.898      0.903      0.614

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    142/300      4.02G     0.9563     0.5079       1.03         27        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.39it/s]
                   all         58        113      0.765      0.912      0.902      0.617

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    143/300      4.02G     0.9677     0.5199      1.033         32        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.29it/s]
                   all         58        113      0.752      0.914      0.903      0.609

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    144/300      4.02G      0.957     0.5096      1.028         24        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.13it/s]
                   all         58        113      0.749       0.92      0.903      0.613

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    145/300      4.02G     0.9354        0.5      1.016         30        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.16it/s]
                   all         58        113      0.749      0.926      0.905      0.616

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    146/300      4.02G      0.951     0.4971      1.033         31        640: 100%|██████████| 328/328 [01:12<00:00,  4.52it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.35it/s]
                   all         58        113      0.744       0.92      0.904      0.612

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    147/300      4.02G     0.9508     0.5079      1.029         30        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.29it/s]
                   all         58        113      0.764      0.938      0.907      0.617

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    148/300      4.02G     0.9516     0.5097      1.026         24        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.35it/s]
                   all         58        113      0.766      0.927      0.906      0.614

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    149/300      4.02G      0.948     0.5138      1.026         26        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.53it/s]
                   all         58        113      0.763       0.92      0.907      0.616

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    150/300      4.02G     0.9393     0.5053      1.022         26        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.08it/s]
                   all         58        113      0.758      0.913      0.908      0.617

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    151/300      4.02G     0.9526     0.5157      1.034         29        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.43it/s]
                   all         58        113      0.749      0.938      0.904      0.613

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    152/300      4.02G     0.9509     0.5051      1.031         27        640: 100%|██████████| 328/328 [01:12<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.19it/s]
                   all         58        113      0.752      0.929      0.901      0.613

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    153/300      4.02G     0.9474     0.5056      1.034         27        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.36it/s]
                   all         58        113      0.749      0.922        0.9      0.614

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    154/300      4.02G     0.9388     0.5095      1.025         27        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.95it/s]
                   all         58        113      0.744        0.9      0.903      0.617

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    155/300      4.02G     0.9419     0.5023      1.026         31        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.30it/s]
                   all         58        113      0.774      0.881      0.906      0.618

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    156/300      4.02G     0.9465     0.5119      1.028         28        640: 100%|██████████| 328/328 [01:12<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.31it/s]
                   all         58        113      0.747       0.92      0.908      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    157/300      4.02G     0.9375     0.4985      1.024         29        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.24it/s]
                   all         58        113      0.747      0.914      0.909       0.62

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    158/300      4.02G     0.9332     0.5086      1.021         21        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.33it/s]
                   all         58        113      0.763      0.909      0.909      0.619

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    159/300      4.02G     0.9385     0.5071      1.019         30        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.30it/s]
                   all         58        113      0.775      0.914      0.909      0.618

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    160/300      4.02G     0.9272     0.4989      1.018         21        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.39it/s]
                   all         58        113       0.77      0.917      0.908      0.616

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    161/300      4.02G      0.929     0.4902      1.015         24        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.27it/s]
                   all         58        113      0.765      0.929      0.909      0.617

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    162/300      4.02G     0.9314     0.5069      1.017         29        640: 100%|██████████| 328/328 [01:12<00:00,  4.52it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.30it/s]
                   all         58        113      0.795      0.893      0.909       0.62

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    163/300      4.04G     0.9293     0.4896      1.023         33        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.31it/s]
                   all         58        113      0.795      0.892      0.908      0.622

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    164/300      4.02G     0.9335     0.5004      1.025         22        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.32it/s]
                   all         58        113      0.793      0.894       0.91      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    165/300      4.02G     0.9261     0.4943      1.021         28        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.29it/s]
                   all         58        113      0.802      0.894      0.911      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    166/300      4.02G     0.9327     0.5041      1.021         23        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.27it/s]
                   all         58        113      0.802      0.896      0.911       0.62

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    167/300      4.02G     0.9233     0.4957      1.015         33        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.27it/s]
                   all         58        113      0.791      0.904      0.912      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    168/300      4.02G     0.9214      0.491      1.017         28        640: 100%|██████████| 328/328 [01:12<00:00,  4.52it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.12it/s]
                   all         58        113      0.791      0.906      0.913      0.619

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    169/300      4.02G     0.9136     0.4847      1.016         27        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.31it/s]
                   all         58        113      0.794       0.92      0.914      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    170/300      4.02G      0.927     0.4965      1.024         29        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.08it/s]
                   all         58        113      0.795      0.927      0.915      0.619

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    171/300      4.02G     0.9085     0.4847      1.013         43        640: 100%|██████████| 328/328 [01:12<00:00,  4.52it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.23it/s]
                   all         58        113      0.793      0.929      0.918       0.62

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    172/300      4.02G     0.9026     0.4824      1.009         35        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.15it/s]
                   all         58        113      0.795      0.929      0.919      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    173/300      4.02G     0.9106     0.4892      1.018         26        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.34it/s]
                   all         58        113      0.794      0.929       0.92       0.62

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    174/300      4.02G     0.9184     0.4824      1.014         39        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.23it/s]
                   all         58        113       0.79      0.933       0.92      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    175/300      4.02G     0.9033     0.4913      1.011         31        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.48it/s]
                   all         58        113      0.789      0.925       0.92      0.618

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    176/300      4.02G     0.9055      0.483      1.007         24        640: 100%|██████████| 328/328 [01:13<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.23it/s]
                   all         58        113       0.79      0.931       0.92      0.617

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    177/300      4.02G      0.897     0.4787      1.004         30        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.27it/s]
                   all         58        113      0.816        0.9      0.922      0.622

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    178/300      4.02G     0.8958     0.4754      1.004         30        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.22it/s]
                   all         58        113      0.816      0.901      0.921      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    179/300      4.02G     0.9059     0.4786      1.009         23        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.31it/s]
                   all         58        113       0.79      0.938       0.92      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    180/300      4.02G     0.9043     0.4824      1.014         26        640: 100%|██████████| 328/328 [01:12<00:00,  4.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.30it/s]
                   all         58        113      0.792      0.929      0.919      0.623

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    181/300      4.02G     0.9102     0.4867      1.013         31        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.15it/s]
                   all         58        113      0.813      0.903      0.919      0.621

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    182/300      4.02G     0.8935     0.4727      1.004         31        640: 100%|██████████| 328/328 [01:12<00:00,  4.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.08it/s]
                   all         58        113       0.81      0.905      0.918       0.62

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    183/300      4.02G     0.8952     0.4681      1.007         22        640: 100%|██████████| 328/328 [01:12<00:00,  4.49it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.88it/s]
                   all         58        113       0.81      0.906      0.917       0.62

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    184/300      4.02G     0.8995     0.4817      1.015         30        640: 100%|██████████| 328/328 [01:16<00:00,  4.31it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  3.48it/s]
                   all         58        113       0.81      0.903      0.918      0.622

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    185/300      4.02G     0.8893     0.4707      1.009         32        640: 100%|██████████| 328/328 [01:13<00:00,  4.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  4.39it/s]
                   all         58        113      0.811      0.903      0.918      0.623
EarlyStopping: Training stopped early as no improvement observed in last 100 epochs. Best results observed at epoch 85, best model saved as best.pt.
To update EarlyStopping(patience=100) pass a new patience value, i.e. `patience=300` or use `patience=0` to disable EarlyStopping.

185 epochs completed in 3.837 hours.
Optimizer stripped from weights\bib_detection\weights\last.pt, 19.2MB
Optimizer stripped from weights\bib_detection\weights\best.pt, 19.2MB

Validating weights\bib_detection\weights\best.pt...
Ultralytics 8.3.80 🚀 Python-3.10.16 torch-2.5.1 CUDA:0 (NVIDIA GeForce RTX 3060 Laptop GPU, 6144MiB)
YOLO11s summary (fused): 100 layers, 9,413,187 parameters, 0 gradients, 21.3 GFLOPs
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 2/2 [00:00<00:00,  2.82it/s]
                   all         58        113      0.832      0.832      0.907      0.634
Speed: 0.3ms preprocess, 4.9ms inference, 0.0ms loss, 1.0ms postprocess per image
Results saved to weights\bib_detection
Warning: Could not plot all metrics due to: 'DetMetrics' object has no attribute 'epoch_time'. See valid attributes below.

    Utility class for computing detection metrics such as precision, recall, and mean average precision (mAP) of an
    object detection model.

    Args:
        save_dir (Path): A path to the directory where the output plots will be saved. Defaults to current directory.
        plot (bool): A flag that indicates whether to plot precision-recall curves for each class. Defaults to False.
        on_plot (func): An optional callback to pass plots path and data when they are rendered. Defaults to None.
        names (dict of str): A dict of strings that represents the names of the classes. Defaults to an empty tuple.

    Attributes:
        save_dir (Path): A path to the directory where the output plots will be saved.
        plot (bool): A flag that indicates whether to plot the precision-recall curves for each class.
        on_plot (func): An optional callback to pass plots path and data when they are rendered.
        names (dict of str): A dict of strings that represents the names of the classes.
        box (Metric): An instance of the Metric class for storing the results of the detection metrics.
        speed (dict): A dictionary for storing the execution time of different parts of the detection process.

    Methods:
        process(tp, conf, pred_cls, target_cls): Updates the metric results with the latest batch of predictions.
        keys: Returns a list of keys for accessing the computed detection metrics.
        mean_results: Returns a list of mean values for the computed detection metrics.
        class_result(i): Returns a list of values for the computed detection metrics for a specific class.
        maps: Returns a dictionary of mean average precision (mAP) values for different IoU thresholds.
        fitness: Computes the fitness score based on the computed detection metrics.
        ap_class_index: Returns a list of class indices sorted by their average precision (AP) values.
        results_dict: Returns a dictionary that maps detection metric keys to their computed values.
        curves: TODO
        curves_results: TODO

Trying simplified plotting...
Training results plot saved to weights\bib_detection_results.png
    Utility class for computing detection metrics such as precision, recall, and mean average precision (mAP) of an
    object detection model.

    Args:
        save_dir (Path): A path to the directory where the output plots will be saved. Defaults to current directory.
        plot (bool): A flag that indicates whether to plot precision-recall curves for each class. Defaults to False.
        on_plot (func): An optional callback to pass plots path and data when they are rendered. Defaults to None.
        names (dict of str): A dict of strings that represents the names of the classes. Defaults to an empty tuple.

    Attributes:
        save_dir (Path): A path to the directory where the output plots will be saved.
        plot (bool): A flag that indicates whether to plot the precision-recall curves for each class.
        on_plot (func): An optional callback to pass plots path and data when they are rendered.
        names (dict of str): A dict of strings that represents the names of the classes.
        box (Metric): An instance of the Metric class for storing the results of the detection metrics.
        speed (dict): A dictionary for storing the execution time of different parts of the detection process.

    Methods:
        process(tp, conf, pred_cls, target_cls): Updates the metric results with the latest batch of predictions.
        keys: Returns a list of keys for accessing the computed detection metrics.
        mean_results: Returns a list of mean values for the computed detection metrics.
        class_result(i): Returns a list of values for the computed detection metrics for a specific class.
        maps: Returns a dictionary of mean average precision (mAP) values for different IoU thresholds.
        fitness: Computes the fitness score based on the computed detection metrics.
        ap_class_index: Returns a list of class indices sorted by their average precision (AP) values.
        results_dict: Returns a dictionary that maps detection metric keys to their computed values.
        curves: TODO
        curves_results: TODO