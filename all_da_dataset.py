"""Separate train/validation view lists configured in YAML; subject folds unchanged."""
from mvit.datasets.tractoembedding import Tractoembedding

class AllDaTraining(Tractoembedding):
    def __init__(self,cfg,fold):
        self.views=list(cfg.TRAIN_DA_VIEWS)
        if not self.views or len(set(self.views))!=len(self.views):
            raise ValueError("Training view list must be nonempty and unique")
        if any(v!="da-full" and (not v.startswith("da-") or not v[3:].isdigit() or int(v[3:])<1) for v in self.views):
            raise ValueError("Invalid training da view")
        own=cfg.clone()
        # Base __load__ treats DATA_AUG_NUM=1 as a forced da-full request.
        own.DATA_AUG_NUM=max(2,len(self.views))
        super().__init__(own,"train",fold)

    def __len__(self):
        return len(self.data)*len(self.views)

    def decode_index(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        subject,view_index=divmod(index,len(self.views))
        view=self.views[view_index]
        augmentation=None if view=="da-full" else int(view[3:])-1
        return subject,view,augmentation

    def __getitem__(self,index):
        subject,view,augmentation=self.decode_index(index)
        image=self.__load__(subject,augmentation)
        if image is None:
            raise RuntimeError(f"Cannot load required training view {self.data[subject,0]}/{view}")
        label=int(self.data[subject,1])
        if self.return_subid:return image,label,self.data[subject,0]
        return image,label

def make_datasets(cfg,fold):
    if list(cfg.VAL_DA_VIEWS)!=["da-full"]:
        raise ValueError("This experiment requires validation only on da-full")
    train=AllDaTraining(cfg,fold)
    validation_cfg=cfg.clone()
    validation_cfg.DATA_AUG_NUM=1
    validation=Tractoembedding(validation_cfg,"val",fold)
    return train,validation

