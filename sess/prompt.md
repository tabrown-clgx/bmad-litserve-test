I am building an API for serving an object detection model. I suspect we will do an object detection or                                                 
    Segmentation model  that's relatively small such as mobile net V3. The output classes in their names will be updated over time, 
but today we just need to deploy anything that works for performance test testing - coco weights from hf are good.  
The service will be                                                
    launched in vertex AI. We will need a container to deploy this in. We will use litserve to actually serve the model. 
We will load the model weights from a GCS bucket.
