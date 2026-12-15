from app.support import Retriever
if __name__=='__main__':
    r=Retriever(chroma=True,rebuild=True)
    print('Collection count:',r.collection.count(),'dimension:',r.X.shape[1]); print('Filtered refund:',r.dense('refund cancelled order',category='RF'))
