import tensorflow as tf
import numpy as np
m=tf.keras.models.load_model('models/gesture_cnn.keras',compile=False)
# Explicit inference graph prevents training-only augmentation from being exported.
@tf.function(input_signature=[tf.TensorSpec([1,160,160,3],tf.float32)])
def infer(x): return m(x,training=False)
c=tf.lite.TFLiteConverter.from_concrete_functions([infer.get_concrete_function()],m)
# Keep float32 for close agreement with original predictions.
b=c.convert(); open('models/gesture_cnn.tflite','wb').write(b)
i=tf.lite.Interpreter(model_content=b); i.allocate_tensors()
x=np.random.default_rng(42).uniform(0,255,(1,160,160,3)).astype('float32')
i.set_tensor(i.get_input_details()[0]['index'],x); i.invoke()
np.testing.assert_allclose(i.get_tensor(i.get_output_details()[0]['index']),m(x,training=False).numpy(),atol=0.002,rtol=0.01)
print('Conversion check passed')
