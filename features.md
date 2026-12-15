This is mainly a document to keep track of current branches meant to implement certain aspects, or to simply refactor code to be more efficient/modular.

# Branches
### master
- Contains all up-to-date code

### Serialization
- Logic to save and load weights/bias parameters of a network to and from a file.

# Past Branches
### ActivationRefactor
#### Merged 23/11/2026
- Have a super parent interface and allow creation of activation functions as subclass that implement, and override respective logic
### Optimizers
#### Merged 10/12/2026
- Similarly to the architecture for implementing logic for activations, have the architecture defined for optimizers for now such as GD (stochastic, full/mini batch) and Adam
