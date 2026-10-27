## The Encode Process 
 (text → ID)   
First, break the text down into individual characters (or bytes). Then, repeatedly use a lookup to check if any adjacent pair of tokens exists in the vocabulary; if it does, merge the pair with the highest score. Continue this process until no further merges are possible.

- Step 1. Add BOS and dummy prefix    
- Step 2 Split into UTF-8 code points. Each code point found in vocab maps to its token id.
- Step 3 BPE round 1. Concatenate each adjacent pair, look it up, merge the highest score (ties: leftmost).
```diff
#       present in the vocabulary after concatenation
Round |  Candidate ( score)                              |Selected| Result
   1  | ␣h(-1.5)、he(-4.0)、ll(-2.0)、lo(-5.0)            | ␣h     | [␣h] e l l o
 ---- | ------------------------------------------------ | ------ | ----------------
   2  | ␣he(-1.0)、ll(-2.0)、lo(-5.0)                     | ␣he    | [␣he] l l o
   3  | ll(-2.0)、lo(-5.0)                               | ll     | [␣he] [ll] o
   4  | llo(-1.8)                                        | llo    | [␣he] [llo]
   5  | ␣hello(-0.5)                                     | ␣hello  | [␣hello]
   6  | No adjacent pairs are present in the vocabulary. | stop   | output [<s>, ␣hello]
```



## The decode Process
(ID → text)   
Retrieve the bytes corresponding to each ID from the vocabulary, concatenate them, and then decode the result using UTF-8.