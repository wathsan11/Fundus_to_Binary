from tensorflow.keras.callbacks import ModelCheckpoint

class CustomModelCheckpoint(ModelCheckpoint):

    def on_epoch_end(self, epoch, logs = None):

        if (epoch+1)%25 == 0:
            self.filepath = f"unet_checkpoint_epoch_{epoch+1}.keras" 
            super().on_epoch_end(epoch, logs)

        