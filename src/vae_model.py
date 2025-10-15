"""
Variational Autoencoder (VAE) Model
Deep learning model for learning latent representations of audio spectrograms.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import numpy as np
import os
from typing import Tuple, Optional


class Sampling(layers.Layer):
    """
    Sampling layer for VAE reparameterization trick.
    """
    
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class VAEModel:
    """
    Variational Autoencoder for music spectrogram compression and generation.
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (128, 128, 1),
        latent_dim: int = 128,
        learning_rate: float = 0.001
    ):
        """
        Initialize the VAE model.
        
        Args:
            input_shape: Shape of input spectrograms (height, width, channels)
            latent_dim: Dimensionality of the latent space
            learning_rate: Learning rate for optimizer
        """
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        
        self.encoder = None
        self.decoder = None
        self.vae = None
        
    def build_encoder(self) -> models.Model:
        """
        Build the encoder network.
        
        Returns:
            Encoder model
        """
        encoder_inputs = keras.Input(shape=self.input_shape, name='encoder_input')
        
        x = layers.Conv2D(32, 3, activation="relu", strides=2, padding="same")(encoder_inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, 3, activation="relu", strides=2, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(256, 3, activation="relu", strides=2, padding="same")(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.Flatten()(x)
        x = layers.Dense(512, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        
        z_mean = layers.Dense(self.latent_dim, name="z_mean")(x)
        z_log_var = layers.Dense(self.latent_dim, name="z_log_var")(x)
        z = Sampling()([z_mean, z_log_var])
        
        encoder = models.Model(
            encoder_inputs,
            [z_mean, z_log_var, z],
            name="encoder"
        )
        
        return encoder
    
    def build_decoder(self) -> models.Model:
        """
        Build the decoder network.
        
        Returns:
            Decoder model
        """
        latent_inputs = keras.Input(shape=(self.latent_dim,), name='decoder_input')
        
        # Calculate the shape before flattening in encoder
        # After 4 stride-2 convolutions: (128, 128) -> (8, 8)
        x = layers.Dense(8 * 8 * 256, activation="relu")(latent_inputs)
        x = layers.Reshape((8, 8, 256))(x)
        
        x = layers.Conv2DTranspose(256, 3, activation="relu", strides=2, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2DTranspose(128, 3, activation="relu", strides=2, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2DTranspose(64, 3, activation="relu", strides=2, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2DTranspose(32, 3, activation="relu", strides=2, padding="same")(x)
        x = layers.BatchNormalization()(x)
        
        decoder_outputs = layers.Conv2DTranspose(
            self.input_shape[2],
            3,
            activation="sigmoid",
            padding="same",
            name='decoder_output'
        )(x)
        
        decoder = models.Model(latent_inputs, decoder_outputs, name="decoder")
        
        return decoder
    
    def build_vae(self):
        """Build the complete VAE model."""
        self.encoder = self.build_encoder()
        self.decoder = self.build_decoder()
        
        # VAE model
        encoder_inputs = keras.Input(shape=self.input_shape)
        z_mean, z_log_var, z = self.encoder(encoder_inputs)
        reconstructed = self.decoder(z)
        
        self.vae = models.Model(encoder_inputs, reconstructed, name="vae")
        
        # Add KL divergence loss
        kl_loss = -0.5 * tf.reduce_mean(
            z_log_var - tf.square(z_mean) - tf.exp(z_log_var) + 1
        )
        self.vae.add_loss(kl_loss)
        
        # Compile model
        self.vae.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        return self.vae
    
    def train(
        self,
        train_data: np.ndarray,
        validation_data: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        checkpoint_dir: str = "models/checkpoints",
        early_stopping_patience: int = 10
    ):
        """
        Train the VAE model.
        
        Args:
            train_data: Training data array
            validation_data: Optional validation data array
            epochs: Number of training epochs
            batch_size: Batch size for training
            checkpoint_dir: Directory to save model checkpoints
            early_stopping_patience: Patience for early stopping
        """
        if self.vae is None:
            self.build_vae()
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        callbacks = [
            ModelCheckpoint(
                filepath=os.path.join(checkpoint_dir, 'vae_best.h5'),
                save_best_only=True,
                monitor='val_loss' if validation_data is not None else 'loss',
                mode='min',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss' if validation_data is not None else 'loss',
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if validation_data is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        history = self.vae.fit(
            train_data,
            train_data,  # Autoencoder uses input as target
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(validation_data, validation_data) if validation_data is not None else None,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def encode(self, data: np.ndarray) -> np.ndarray:
        """
        Encode data to latent space.
        
        Args:
            data: Input data array
            
        Returns:
            Latent space representations (z_mean)
        """
        if self.encoder is None:
            raise ValueError("Model not built. Call build_vae() first.")
        
        z_mean, _, _ = self.encoder.predict(data)
        return z_mean
    
    def decode(self, latent_vectors: np.ndarray) -> np.ndarray:
        """
        Decode latent vectors to reconstructions.
        
        Args:
            latent_vectors: Latent space vectors
            
        Returns:
            Reconstructed data
        """
        if self.decoder is None:
            raise ValueError("Model not built. Call build_vae() first.")
        
        return self.decoder.predict(latent_vectors)
    
    def reconstruct(self, data: np.ndarray) -> np.ndarray:
        """
        Reconstruct data through the full VAE.
        
        Args:
            data: Input data array
            
        Returns:
            Reconstructed data
        """
        if self.vae is None:
            raise ValueError("Model not built. Call build_vae() first.")
        
        return self.vae.predict(data)
    
    def save(self, save_dir: str = "models"):
        """
        Save the VAE model components.
        
        Args:
            save_dir: Directory to save models
        """
        os.makedirs(save_dir, exist_ok=True)
        
        if self.vae is not None:
            self.vae.save(os.path.join(save_dir, 'vae_full.h5'))
        if self.encoder is not None:
            self.encoder.save(os.path.join(save_dir, 'encoder.h5'))
        if self.decoder is not None:
            self.decoder.save(os.path.join(save_dir, 'decoder.h5'))
        
        print(f"Models saved to {save_dir}")
    
    def load(self, save_dir: str = "models"):
        """
        Load the VAE model components.
        
        Args:
            save_dir: Directory to load models from
        """
        try:
            self.vae = keras.models.load_model(
                os.path.join(save_dir, 'vae_full.h5'),
                custom_objects={'Sampling': Sampling}
            )
            self.encoder = keras.models.load_model(
                os.path.join(save_dir, 'encoder.h5'),
                custom_objects={'Sampling': Sampling}
            )
            self.decoder = keras.models.load_model(
                os.path.join(save_dir, 'decoder.h5')
            )
            print(f"Models loaded from {save_dir}")
        except Exception as e:
            print(f"Error loading models: {str(e)}")
    
    def summary(self):
        """Print model summaries."""
        if self.encoder is not None:
            print("\n=== Encoder ===")
            self.encoder.summary()
        
        if self.decoder is not None:
            print("\n=== Decoder ===")
            self.decoder.summary()
        
        if self.vae is not None:
            print("\n=== Full VAE ===")
            self.vae.summary()


def main():
    """Example usage of VAEModel."""
    # Create model
    vae_model = VAEModel(
        input_shape=(128, 128, 1),
        latent_dim=128,
        learning_rate=0.001
    )
    
    # Build model
    vae_model.build_vae()
    vae_model.summary()
    
    # Generate dummy data for testing
    dummy_data = np.random.rand(100, 128, 128, 1).astype('float32')
    
    # Train model
    history = vae_model.train(
        train_data=dummy_data,
        epochs=5,
        batch_size=16
    )
    
    # Encode data
    latent_vectors = vae_model.encode(dummy_data[:10])
    print(f"Latent vectors shape: {latent_vectors.shape}")
    
    # Reconstruct data
    reconstructions = vae_model.reconstruct(dummy_data[:10])
    print(f"Reconstructions shape: {reconstructions.shape}")
    
    # Save model
    vae_model.save()


if __name__ == "__main__":
    main()
