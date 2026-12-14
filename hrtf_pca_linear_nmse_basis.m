%% HRTF | TRAIN-ONLY PCA BASIS OPTIMIZED FOR LINEAR-MAGNITUDE NMSE
% Standalone Step 2: SOFA -> SH interpolation -> linear HRTF magnitude ->
% weighted PCA. Produces fixed bases for vmf_set_encoder_nmse_linear_pca_v6.m.
%
% NMSE = mean_s( sum((Ahat_s-A_s).^2) / sum(A_s.^2) ),
% where A_s is the LINEAR HRTF magnitude at 64 directions and 2049 FFT bins.
% Equal weight per subject, not pooled energy weighting.
% Weighted PCA minimizes this mean NMSE over TRAIN subjects for a rank-R
% affine subspace. An unseen subject is projected as z = B'*(A-mu).
% Outputs are unconstrained real amplitudes. Negative predictions are counted;
% only the secondary dB metric clips them at dbFloor for log10.
%
% No plots, no target caches, one MAT file per fold/ear. No test leakage.

clear; clc;
cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.vmfFile = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=10_full.mat');
cfg.rank = 64;               % run again with 64 if needed
cfg.ears = 1:2;              % test one ear first with 1
cfg.foldsToBuild = 1:6;      % test one fold first with 1
cfg.nFolds = 6;
cfg.nValSubjects = 10;
cfg.seed = 42;
cfg.blockRows = 8192;
cfg.dbFloor = 1e-4;        % same magnitude floor as the former pipeline
cfg.overwrite = false;
cfg.outDir = fullfile(cfg.rootDir,'results', ...
    sprintf('magnitude_linear_nmse_pca_basis_R%d',cfg.rank));

assert(isfile(cfg.vmfFile) && isfolder(cfg.dataDir),'Missing vMF or SOFA data.');
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0 && ...
       exist('fibonacci_sphere','file')~=0, 'Required SOFA/SH functions not on path.');
assert(all(ismember(cfg.ears,[1 2])) && all(ismember(cfg.foldsToBuild,1:6)));
assert(cfg.rank>=1 && cfg.dbFloor>0);

V=load(cfg.vmfFile,'subjectIDs','frequencies','freqBins','Nfft','L');
subjectIDs=double(V.subjectIDs(:));
nSubjects=numel(subjectIDs);
Nfft=double(V.Nfft); L=double(V.L); nFreq=Nfft/2+1;
nDirs=64; nSH=(L+1)^2; nFeatures=nDirs*nFreq;
assert(nSubjects==96 && Nfft==4096 && L==16 && nFreq==2049, ...
    'Dataset dimensions differ from the original Step 2.');
assert(isequal(double(V.freqBins(:)),(2:nFreq).'),'Unexpected frequency bins.');
fs=median(double(V.frequencies(:))./(double(V.freqBins(:))-1))*Nfft;
freqHz=(0:nFreq-1)'*fs/Nfft;
assert(max(abs(freqHz(2:end)-double(V.frequencies(:))))<1e-3, ...
    'FFT frequency grid differs from vMF input.');
[dirs64,az64,el64]=fibonacci_sphere(nDirs);
Y64=real_sh_matrix(L,az64,el64);
assert(isequal(size(Y64),[nDirs,nSH]));

% Same subject-level CV splits used by old PCA and vMF encoder.
rng(cfg.seed,'twister');
perm=randperm(nSubjects);
foldID=zeros(nSubjects,1);
foldID(perm)=mod(0:nSubjects-1,cfg.nFolds)+1;
trainIdx=cell(cfg.nFolds,1); valIdx=cell(cfg.nFolds,1); testIdx=cell(cfg.nFolds,1);
for fold=1:cfg.nFolds
    testIdx{fold}=find(foldID==fold);
    available=find(foldID~=fold);
    rng(cfg.seed+10*fold,'twister');
    available=available(randperm(numel(available)));
    valIdx{fold}=sort(available(1:cfg.nValSubjects));
    trainIdx{fold}=setdiff((1:nSubjects)',[valIdx{fold};testIdx{fold}]);
    assert(numel(trainIdx{fold})==70 && numel(valIdx{fold})==10 && ...
           numel(testIdx{fold})==16,'Unexpected CV split.');
end
if ~isfolder(cfg.outDir), mkdir(cfg.outDir); end

pooledNmse=zeros(2,2); % [ear, PCA oracle / weighted-mean baseline]
pooledDbSq=zeros(2,2);
pooledSubjects=zeros(2,1);
pooledPoints=zeros(2,1);

for ear=cfg.ears
    fprintf('\nEar %d: computing linear magnitude targets for %d subjects...\n',ear,nSubjects);
    X=zeros(nFeatures,nSubjects,'single');
    lastPositions=[]; Ymeasured=[];
    for s=1:nSubjects
        id=subjectIDs(s);
        path=fullfile(cfg.dataDir,sprintf('pp%d_HRIRs_measured.sofa',id));
        if ~isfile(path)
            path=fullfile(cfg.dataDir,sprintf('pp%03d_HRIRs_measured.sofa',id));
        end
        assert(isfile(path),'Missing SOFA subject %d.',id);
        sofa=SOFAload(path);
        assert(abs(double(sofa.Data.SamplingRate)-fs)<1e-3, ...
            'Sampling rate mismatch at subject %d.',id);
        pos=double(sofa.SourcePosition(:,1:2));
        if ~isequal(pos,lastPositions)
            Ymeasured=real_sh_matrix(L,deg2rad(pos(:,1)),deg2rad(pos(:,2)));
            lastPositions=pos;
        end
        h=squeeze(sofa.Data.IR(:,ear,:));
        assert(size(h,1)==size(Ymeasured,1),'HRIR direction mismatch.');
        H=fft(double(h),Nfft,2);
        C=Ymeasured\H(:,1:nFreq);
        A=max(abs(Y64*C),cfg.dbFloor); % 64 x 2049, linear magnitude
        assert(all(isfinite(A(:))) && all(A(:)>0),'Invalid HRTF magnitudes.');
        X(:,s)=single(A(:));
        clear sofa h H C A
        if mod(s,16)==0 || s==nSubjects
            fprintf('  SOFA targets %d/%d\n',s,nSubjects);
        end
    end

    for fold=cfg.foldsToBuild
        tr=trainIdx{fold}; va=valIdx{fold}; te=testIdx{fold};
        outFile=fullfile(cfg.outDir,sprintf('fold_%d_ear_%d.mat',fold,ear));
        if isfile(outFile) && ~cfg.overwrite
            T=load(outFile,'basis','meanVec','trainLatent','meta');
            assert(strcmp(T.meta.targetMode,'magnitude_linear_nmse') && ...
                   T.meta.latentDim==cfg.rank && T.meta.ear==ear && ...
                   T.meta.fold==fold && T.meta.dbFloor==cfg.dbFloor && ...
                   isequal(T.meta.trainIdx(:),tr) && ...
                   isequal(T.meta.valIdx(:),va) && ...
                   isequal(T.meta.testIdx(:),te) && ...
                   isequal(size(T.basis),[nFeatures cfg.rank]) && ...
                   numel(T.meanVec)==nFeatures && ...
                   isequal(size(T.trainLatent),[cfg.rank numel(tr)]), ...
                   'Existing basis incompatible. Set overwrite=true if intentional.');
            basis=T.basis; meanVec=T.meanVec;
            fprintf('Fold %d ear %d: using existing PCA file.\n',fold,ear);
        else
            fprintf('Fold %d ear %d: weighted PCA on %d training subjects...\n', ...
                fold,ear,numel(tr));
            tic;
            [basis,meanVec,trainLatent,eigenvalues,explainedPercent,orthErr] = ...
                fitWeightedPCA(X,tr,cfg.rank,cfg.blockRows);
            meta=struct();
            meta.version=3;
            meta.targetMode='magnitude_linear_nmse';
            meta.encoding='max(abs(Y64*C),dbFloor), 64 x 2049, column-major';
            meta.nmseDefinition='mean_s sum((Ahat_s-A_s).^2)/sum(A_s.^2)';
            meta.weightedTrainPCA=true;
            meta.dbFloor=cfg.dbFloor;
            meta.nDirs=nDirs; meta.dirs64=dirs64;
            meta.Nfft=Nfft; meta.L=L; meta.nSH=nSH; meta.nFreq=nFreq;
            meta.nFeatures=nFeatures; meta.fs=fs; meta.freqHz=freqHz;
            meta.ear=ear; meta.fold=fold; meta.latentDim=cfg.rank;
            meta.subjectIDs=subjectIDs; meta.trainIdx=tr;
            meta.valIdx=va; meta.testIdx=te;
            meta.trainIDs=subjectIDs(tr); meta.valIDs=subjectIDs(va);
            meta.testIDs=subjectIDs(te); meta.foldID=foldID; meta.cvSeed=cfg.seed;
            meta.sofaPath=cfg.dataDir; meta.vmfFile=cfg.vmfFile;
            save(outFile,'basis','meanVec','trainLatent','eigenvalues', ...
                'explainedPercent','orthErr','meta','-v7.3');
            fprintf('  Rank=%d | weighted explained variance=%.2f%% | time %.1f s\n', ...
                cfg.rank,explainedPercent(end),toc);
            clear trainLatent eigenvalues explainedPercent orthErr meta
        end
        magnitudeMetrics=evaluateNmsePCA(X,te,subjectIDs,meanVec,basis,cfg.dbFloor);
        magnitudeMetrics.fold=fold;
        magnitudeMetrics.ear=ear;
        magnitudeMetrics.rank=cfg.rank;
        magnitudeMetrics.targetMode='magnitude_linear_nmse';
        save(outFile,'magnitudeMetrics','-append');
        pooledNmse(ear,:)=pooledNmse(ear,:)+ ...
            [sum(magnitudeMetrics.subjectNmse),sum(magnitudeMetrics.baselineSubjectNmse)];
        pooledDbSq(ear,:)=pooledDbSq(ear,:)+magnitudeMetrics.dbSquaredSum;
        pooledSubjects(ear)=pooledSubjects(ear)+numel(te);
        pooledPoints(ear)=pooledPoints(ear)+numel(te)*nFeatures;
        fprintf(['  Fold %d: NMSE PCA %.5f (%.2f%%), baseline %.5f (%.2f%%)', ...
                 ' | dB RMSE PCA %.3f, baseline %.3f | negative %.3f%%\n'], ...
            fold,magnitudeMetrics.nmse,100*magnitudeMetrics.nmse, ...
            magnitudeMetrics.baselineNmse,100*magnitudeMetrics.baselineNmse, ...
            magnitudeMetrics.rmseDb,magnitudeMetrics.baselineRmseDb, ...
            100*magnitudeMetrics.negativeFraction);
        clear basis meanVec magnitudeMetrics
    end
    fprintf('Ear %d (selected folds): NMSE PCA %.5f | baseline %.5f | dB RMSE PCA %.3f\n', ...
        ear,pooledNmse(ear,1)/pooledSubjects(ear), ...
        pooledNmse(ear,2)/pooledSubjects(ear), ...
        sqrt(pooledDbSq(ear,1)/pooledPoints(ear)));
    clear X
end
if numel(cfg.ears)==2
    fprintf('Both ears (selected folds): NMSE PCA %.5f | baseline %.5f\n', ...
        sum(pooledNmse(:,1))/sum(pooledSubjects), ...
        sum(pooledNmse(:,2))/sum(pooledSubjects));
end
fprintf('\nDONE. Bases: %s\n',cfg.outDir);

%% LOCAL FUNCTIONS
function [B,mu,trainLatent,eigenvalues,explained,orthErr] = fitWeightedPCA(X,tr,R,blockRows)
    n=numel(tr);
    assert(R>=1 && R<n,'Rank must be smaller than train subject count.');
    energy=sum(double(X(:,tr)).^2,1); % subject-specific reference energies
    assert(all(isfinite(energy) & energy>0),'Invalid training magnitude energy.');
    w=1./energy;
    mu=single((double(X(:,tr))*w(:))/sum(w)); % NMSE-optimal constant baseline
    Xc=bsxfun(@minus,X(:,tr),mu);
    sw=sqrt(w/n); % weighted objective = mean per-subject normalized SSE

    G=zeros(n,n,'double');
    for a=1:blockRows:size(Xc,1)
        rows=a:min(a+blockRows-1,size(Xc,1));
        Y=bsxfun(@times,double(Xc(rows,:)),sw);
        G=G+Y.'*Y;
    end
    G=(G+G.')/2;
    [U,d]=eig(G,'vector');
    [d,ord]=sort(max(real(d),0),'descend');
    U=U(:,ord);
    assert(d(1)>0 && nnz(d>d(1)*1e-10)>=R, ...
        'Rank exceeds numerically reliable training rank.');
    sr=sqrt(d(1:R));
    B=zeros(size(X,1),R,'single');
    for a=1:blockRows:size(Xc,1)
        rows=a:min(a+blockRows-1,size(Xc,1));
        Y=bsxfun(@times,double(Xc(rows,:)),sw);
        B(rows,:)=single(bsxfun(@rdivide,Y*U(:,1:R),sr.'));
    end
    trainLatent=single(bsxfun(@rdivide, ...
        bsxfun(@times,U(:,1:R).',sr),sw));
    eigenvalues=d;
    explained=100*cumsum(d)/sum(d);
    BtB=double(B.'*B);
    orthErr=max(abs(BtB-eye(R)),[],'all');
    assert(orthErr<1e-2,'Weighted PCA basis orthonormality failed.');
    testZ=double(B.'*(X(:,tr(1))-mu));
    assert(norm(testZ-double(trainLatent(:,1)))/max(norm(testZ),eps)<2e-3, ...
        'Weighted PCA training latents are inconsistent with the saved basis.');
end

function S=evaluateNmsePCA(X,te,subjectIDs,mu,B,dbFloor)
    n=numel(te); nPoints=size(X,1);
    subjectNmse=zeros(n,1); baselineNmse=zeros(n,1);
    subjectRmseDb=zeros(n,1); negativePoints=0; dbSq=zeros(1,2);
    for i=1:n
        x=double(X(:,te(i)));
        z=double(B.')*(x-double(mu));
        pred=double(mu)+double(B)*z;
        meanPred=double(mu);
        energy=sum(x.^2);
        subjectNmse(i)=sum((pred-x).^2)/energy;
        baselineNmse(i)=sum((meanPred-x).^2)/energy;
        negativePoints=negativePoints+nnz(pred<0);
        xDb=20*log10(max(x,dbFloor));
        predDb=20*log10(max(pred,dbFloor));
        meanDb=20*log10(max(meanPred,dbFloor));
        de=xDb-predDb; db= xDb-meanDb;
        dbSq=dbSq+[sum(de.^2),sum(db.^2)];
        subjectRmseDb(i)=sqrt(mean(de.^2));
    end
    S.subjectIDs=subjectIDs(te);
    S.subjectNmse=subjectNmse;
    S.baselineSubjectNmse=baselineNmse;
    S.subjectRmseDb=subjectRmseDb;
    S.nmse=mean(subjectNmse);
    S.baselineNmse=mean(baselineNmse);
    S.globalNmse=NaN; % per-subject NMSE is the metric used for model selection
    S.rmseDb=sqrt(dbSq(1)/(n*nPoints));
    S.baselineRmseDb=sqrt(dbSq(2)/(n*nPoints));
    S.dbSquaredSum=dbSq;
    S.negativeFraction=negativePoints/(n*nPoints);
    S.dbFloor=dbFloor;
end
