## The Encode Process 
 (text → ID)   
First, break the text down into individual characters (or bytes). Then, repeatedly use a lookup to check if any adjacent pair of tokens exists in the vocabulary; if it does, merge the pair with the highest score. Continue this process until no further merges are possible.


## The decode Process
(ID → text)   
Retrieve the bytes corresponding to each ID from the vocabulary, concatenate them, and then decode the result using UTF-8.