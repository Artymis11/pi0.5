"""Single task, no runtime prompt formatter, no robot IO."""
GOAL='Press all four buttons in random order, once each per group. Keep going without consecutive repeats.'
COLORS=('pink','gray','yellow','green')
def summary(tokens):
    return ' '.join(c+' '+('done' if t else 'pending')+'.' for c,t in zip(COLORS,tokens,strict=True))
