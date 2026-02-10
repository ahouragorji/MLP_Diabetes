from mytorch import Tensor

def BinaryCrossEntropy(preds: Tensor, label: Tensor) -> Tensor:
  
    
  
    term_1 = label * preds.log()
    
  
    term_2 = (1 - label) * (1 - preds).log()
    
    # Sum and negate
    bce_loss = -(term_1 + term_2).sum()
    
    return bce_loss