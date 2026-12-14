%% HRTF All-in-One: FOUR CONTROLLED DIRECT-PREDICTION EXPERIMENTS
% A: direct MLP, absolute HRTF dB, dB MSE
% B: direct MLP, train-ear-mean residual dB, dB MSE
% C: frequency Conv1D decoder (TRAINABLE, not PCA), residual dB, dB MSE
% D: same CNN, residual dB, dB+linear-magnitude+spectral-slope loss
%
% INPUT: 10 or 20 frequency-sorted K=1 vMF models, 5 parameters/model,
%        plus ear 0/1. There is NO target-frequency input.
% OUTPUT: the entire HRTF MAGNITUDE at 2049 FFT bins x 64 directions,
%         in one neural-network forward pass for each subject and ear.
%         No PCA output basis, no PCA scores, no fixed decoder.
%
% PCA is used ONLY to choose the input frequency indices on TRAIN subjects.
% All models use the same 6 subject-disjoint CV folds, selected frequencies,
% target, normalization and (where applicable) mean residuals.
%
% MATLAB R2022a+ with Deep Learning Toolbox (dlnetwork, dlarray,
% functionLayer, transposedConv1dLayer). SOFAload and real_sh_matrix must
% be on the MATLAB path. Runs on CPU; a supported GPU is optional.
%
% RUN: section 0 once, then section 1, section 2, section 3.
% A full run trains 4 variants x 2 input counts x 6 folds = 48 networks.
% For a smoke test first use cfg.foldsToTrain=1, cfg.maxEpochs=2,
% cfg.foldsToCompare=1, then SWITCH TO A NEW cfg.outDir for the full run.
%
% IMPORTANT: MATLAB / HUTUBS files are not available in the author's
% environment; check the assertions and smoke-test on your installation.

%% ===== SECTION 0: SETTINGS, DATA, SUBJECT-LEVEL SPLITS =====
clear; close all; clc;

cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.vmfFile = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=1_full.mat');
cfg.pcaFile = fullfile(cfg.rootDir,'results','vmf_subject_centered_pca', ...
    'subject_centered_pca.mat');
cfg.outDir = fullfile(cfg.rootDir,'results','vmf_fullband_A_B_C_D_v1');

cfg.bandCounts = [10 20];
cfg.inputRangeHz = [2000 10000];
cfg.minSpacingHz = 200;
cfg.nFolds = 6;
cfg.nValSubjects = 10;
cfg.seed = 42;
cfg.variants = {'A','B','C','D'};
cfg.foldsToTrain = 1:6;
cfg.foldsToCompare = 1:6;

% Training parameters (identical training budget for all four variants).
cfg.maxEpochs = 250;
cfg.batchSize = 8;
cfg.validationBatchSize = 8;
cfg.learnRate = 3e-4;
cfg.l2 = 1e-6;
cfg.validationPatience = 25;
cfg.minDelta = 1e-5;            % Change in NORMALIZED validation loss.
cfg.dbScale = 10;               % Divide dB targets by this before training.
cfg.dbFloor = 1e-4;             % Explicit magnitude floor for dB losses.
cfg.executionEnvironment = 'auto';  % 'auto' | 'cpu' | 'gpu'.
cfg.mlpWidth = 128;
cfg.mlpHeadWidth = 32;
cfg.cnnSeedFreq = 128;
cfg.cnnSeedChannels = 24;
cfg.cnnWidth = 32;
cfg.dropoutRate = 0.10;
cfg.lambdaLinear = 0.25;        % D only. Scaled linear-magnitude MSE.
cfg.lambdaSlope = 0.20;         % D only. Frequency-difference dB MSE.
cfg.plotTraining = false;       % Per-fold loss history is always stored.
cfg.vizSubjectID = 3;
cfg.vizEar = 1;
cfg.vizFreqHz = 5000;
cfg.vizNbands = 20;
cfg.vizVariant = 'D';

assert(exist('dlnetwork','class')==8, 'Requires MATLAB Deep Learning Toolbox.');
assert(exist('hrtf_vmf_seed_reshape','file')~=0, ...
    'Place hrtf_vmf_seed_reshape.m in the SAME folder as this script.');
assert(exist('transposedConv1dLayer','file')~=0, ...
    'transposedConv1dLayer requires MATLAB R2022a or later.');
assert(ismember(cfg.executionEnvironment,{'auto','cpu','gpu'}), ...
    'Invalid executionEnvironment.');
useGPU = false;
if ~strcmp(cfg.executionEnvironment,'cpu')
    if exist('canUseGPU','file')~=0
        useGPU = canUseGPU;
    else
        useGPU = (exist('gpuDeviceCount','file')~=0 && gpuDeviceCount>0);
    end
    if strcmp(cfg.executionEnvironment,'gpu')
        assert(useGPU,'GPU requested, but no supported MATLAB GPU is available.');
    end
end
fprintf('Execution device: %s\n',iIf(useGPU,'GPU','CPU'));
if ~isfolder(cfg.outDir),mkdir(cfg.outDir);end

V = load(cfg.vmfFile,'allModels','subjectIDs','frequencies','freqBins','Nfft','L');
P = load(cfg.pcaFile,'X','subjects','freqHz','dirs64', ...
    'featureMode','components','ear');
D.subjectIDs = V.subjectIDs(:);
D.nSubjects = numel(D.subjectIDs);
D.Nfft = double(V.Nfft);
D.L = double(V.L);
D.nFreq = D.Nfft/2+1;
D.freqBins = (1:D.nFreq).';
D.dirs = double(P.dirs64);
D.nDirs = size(D.dirs,1);
D.nOutput = D.nFreq*D.nDirs;
assert(D.nSubjects==96 && D.nDirs==64 && D.nFreq==2049, ...
    'This version expects 96 subjects, 64 directions and 2049 FFT bins.');
assert(max(abs(vecnorm(D.dirs,2,2)-1))<1e-5, ...
    'dirs64 does not contain unit Cartesian vectors.');
assert(strcmpi(char(P.featureMode),'raw') && ...
    isequal(P.components(:),(1:10).') && ismember(P.ear,1:2), ...
    'PCA input frequency-selection source must be raw K=10 maps.');

vmfBins = double(V.freqBins(:));
vmfHz = double(V.frequencies(:));
assert(isequal(vmfBins,(2:D.nFreq).'),'K=1 vMF bins must cover 2:Nyquist.');
D.fs = median(vmfHz./(vmfBins-1))*D.Nfft;
D.freqHz = (D.freqBins-1)*D.fs/D.Nfft;
assert(max(abs(D.freqHz(2:end)-vmfHz))<1e-4, ...
    'K=1 frequencies and FFT frequency axis do not agree.');
selVMF = find(vmfHz>=cfg.inputRangeHz(1) & vmfHz<=cfg.inputRangeHz(2));
D.inputFreqHz = vmfHz(selVMF);
D.inputFFTbins = vmfBins(selVMF);
D.nCandidates = numel(selVMF);
assert(D.nCandidates>=max(cfg.bandCounts),'Too few candidate vMF bins.');
[matched,pSubjectPos] = ismember(D.subjectIDs,P.subjects(:));
assert(all(matched),'PCA source is missing one or more subjects.');
pcaHz = double(P.freqHz(:));
[deltaHz,pFreqPos] = min(abs(bsxfun(@minus, ...
    pcaHz,D.inputFreqHz.')),[],1);
pFreqPos = pFreqPos(:);
assert(all(deltaHz(:)<D.fs/(2*D.Nfft)+1e-4) && ...
    numel(unique(pFreqPos))==D.nCandidates, ...
    'vMF and PCA candidate frequencies are inconsistent.');
assert(size(P.X,2)==64 && size(P.X,1)==numel(P.subjects) && ...
    size(P.X,3)==numel(pcaHz),'Unexpected PCA input map dimensions.');
D.pcaMaps = single(P.X(pSubjectPos,:,pFreqPos));
D.vmfFeatures = zeros(D.nSubjects,D.nCandidates,2,5,'single');
for s=1:D.nSubjects
    for k=1:D.nCandidates
        for e=1:2
            m = V.allModels{s,selVMF(k),e};
            assert(m.K==1 && numel(m.mu)==3 && numel(m.kappa)==1, ...
                'Every input model must have K=1.');
            feature = [double(m.mu(:)).',log1p(double(m.kappa)), ...
                log1p(double(m.scale))];
            assert(all(isfinite(feature)),'Nonfinite input vMF feature.');
            D.vmfFeatures(s,k,e,:) = reshape(single(feature),1,1,1,5);
        end
    end
end
clear V P vmfBins vmfHz pcaHz pFreqPos pSubjectPos matched deltaHz ...
    selVMF s k e m feature

% Read only a VERIFIED matching SOFA -> complex-SH-interpolated target cache.
cacheFile = fullfile(cfg.outDir,'original_fullband_magnitude64.mat');
priorCaches = {fullfile(cfg.rootDir,'results', ...
    'vmf_all_in_one_fullband_direct_v1','original_fullband_magnitude64.mat'), ...
    fullfile(cfg.rootDir,'results', ...
    'vmf_all_in_one_fullband_pca_v1','original_fullband_magnitude64.mat')};
if ~isfile(cacheFile)
    for j=1:numel(priorCaches)
        if isfile(priorCaches{j})
            cacheFile = priorCaches{j};
            break;
        end
    end
end
if isfile(cacheFile)
    T=load(cacheFile,'M4','subjectIDs','freqBins','dirs','Nfft','L');
    assert(isequal(T.subjectIDs(:),D.subjectIDs) && ...
        isequal(T.freqBins(:),D.freqBins) && ...
        isequal(size(T.dirs),size(D.dirs)) && ...
        max(abs(double(T.dirs(:))-D.dirs(:)))<1e-10 && ...
        double(T.Nfft)==D.Nfft && double(T.L)==D.L, ...
        'Existing SOFA target cache is incompatible with this experiment.');
    M4=T.M4;
    clear T
else
    [az64,el64,~]=cart2sph(D.dirs(:,1),D.dirs(:,2),D.dirs(:,3));
    Y64 = real_sh_matrix(D.L,az64,el64);
    M4 = zeros(D.nSubjects,D.nFreq,2,D.nDirs,'single');
    for s=1:D.nSubjects
        id=D.subjectIDs(s);
        sofaPath=fullfile(cfg.dataDir,sprintf('pp%d_HRIRs_measured.sofa',id));
        if ~isfile(sofaPath)
            sofaPath=fullfile(cfg.dataDir,sprintf('pp%03d_HRIRs_measured.sofa',id));
        end
        assert(isfile(sofaPath),'SOFA file not found for subject %d.',id);
        sofa=SOFAload(sofaPath);
        assert(abs(double(sofa.Data.SamplingRate)-D.fs)<1e-4, ...
            'SOFA sampling rate differs from vMF data.');
        Ymeas=real_sh_matrix(D.L,deg2rad(sofa.SourcePosition(:,1)), ...
            deg2rad(sofa.SourcePosition(:,2)));
        for e=1:2
            h=squeeze(sofa.Data.IR(:,e,:));
            H=fft(h,D.Nfft,2);
            coeff=Ymeas\H(:,D.freqBins);
            magnitude=abs(Y64*coeff);       % 64 directions x 2049 bins
            M4(s,:,e,:)=reshape(single(magnitude.'), ...
                [1,D.nFreq,1,D.nDirs]);
        end
        fprintf('Reconstructed SOFA target %d/%d\n',s,D.nSubjects);
    end
    subjectIDs=D.subjectIDs; freqBins=D.freqBins;
    dirs=D.dirs; Nfft=D.Nfft; L=D.L;
    save(cacheFile,'M4','subjectIDs','freqBins','dirs','Nfft','L','-v7.3');
    clear subjectIDs freqBins dirs Nfft L az64 el64 Y64
end
assert(isequal(size(M4),[D.nSubjects,D.nFreq,2,D.nDirs]) && ...
    all(isfinite(M4(:))) && all(M4(:)>=0), ...
    'Invalid full-band HRTF magnitude target.');
D.Y = reshape(permute(M4,[1 3 4 2]),D.nSubjects*2,D.nOutput);
assert(isequal(D.Y(1,1:64),reshape(M4(1,1,1,:),1,64)) && ...
    isequal(D.Y(D.nSubjects+1,end-63:end), ...
    reshape(M4(1,end,2,:),1,64)), ...
    'Unexpected ear or frequency/direction target ordering.');
clear M4 cacheFile priorCaches j
D.Ydb = single(20*log10(max(D.Y,single(cfg.dbFloor))));

cv.subjectIDs=D.subjectIDs;
cv.foldID=zeros(D.nSubjects,1);
cv.trainIdx=cell(cfg.nFolds,1);
cv.valIdx=cell(cfg.nFolds,1);
cv.testIdx=cell(cfg.nFolds,1);
rng(cfg.seed,'twister');
perm=randperm(D.nSubjects);
cv.foldID(perm)=mod(0:D.nSubjects-1,cfg.nFolds)+1;
for fold=1:cfg.nFolds
    cv.testIdx{fold}=find(cv.foldID==fold);
    available=find(cv.foldID~=fold);
    rng(cfg.seed+10*fold,'twister');
    available=available(randperm(numel(available)));
    cv.valIdx{fold}=sort(available(1:cfg.nValSubjects));
    cv.trainIdx{fold}=setdiff((1:D.nSubjects)', ...
        [cv.valIdx{fold};cv.testIdx{fold}]);
    assert(isempty(intersect(cv.trainIdx{fold},cv.valIdx{fold})) && ...
        isempty(intersect(cv.trainIdx{fold},cv.testIdx{fold})) && ...
        isempty(intersect(cv.valIdx{fold},cv.testIdx{fold})), ...
        'Subject leakage between train, validation and test.');
end
assert(all(accumarray(cv.foldID,1,[cfg.nFolds,1])==16), ...
    'Expected 16 held-out subjects per fold.');
clear perm available fold

% Immutable manifest: prevents accidental mixing with another experiment.
spec.version=4;
spec.subjectIDs=D.subjectIDs;
spec.freqBins=D.freqBins;
spec.dirs=D.dirs;
spec.pcaFile=cfg.pcaFile;
spec.vmfFile=cfg.vmfFile;
spec.bandCounts=cfg.bandCounts;
spec.inputRangeHz=cfg.inputRangeHz;
spec.minSpacingHz=cfg.minSpacingHz;
spec.nFolds=cfg.nFolds;
spec.nValSubjects=cfg.nValSubjects;
spec.seed=cfg.seed;
spec.maxEpochs=cfg.maxEpochs;
spec.batchSize=cfg.batchSize;
spec.learnRate=cfg.learnRate;
spec.l2=cfg.l2;
spec.validationPatience=cfg.validationPatience;
spec.minDelta=cfg.minDelta;
spec.dbScale=cfg.dbScale;
spec.dbFloor=cfg.dbFloor;
spec.mlpWidth=cfg.mlpWidth;
spec.mlpHeadWidth=cfg.mlpHeadWidth;
spec.cnnSeedFreq=cfg.cnnSeedFreq;
spec.cnnSeedChannels=cfg.cnnSeedChannels;
spec.cnnWidth=cfg.cnnWidth;
spec.dropoutRate=cfg.dropoutRate;
spec.lambdaLinear=cfg.lambdaLinear;
spec.lambdaSlope=cfg.lambdaSlope;
manifest=fullfile(cfg.outDir,'experiment_manifest.mat');
if isfile(manifest)
    A=load(manifest,'spec','cv');
    assert(isequaln(A.spec,spec) && isequaln(A.cv,cv), ...
        'Experiment settings differ from saved results: choose a NEW outDir.');
    clear A
else
    assert(isempty(dir(fullfile(cfg.outDir,'Variant_*'))), ...
        'Unmanifested model outputs already exist. Choose a fresh outDir.');
    save(manifest,'spec','cv','-v7.3');
end
fprintf('\nREADY: %d subjects, %d output bins x %d directions.\n', ...
    D.nSubjects,D.nFreq,D.nDirs);
fprintf('Train/val/test subject counts per fold: %d/%d/%d\n', ...
    numel(cv.trainIdx{1}),numel(cv.valIdx{1}),numel(cv.testIdx{1}));

%% ===== SECTION 1: TRAIN AND SAVE A, B, C, D FOR TOP 10 / TOP 20 =====
for fold=cfg.foldsToTrain
    tr=cv.trainIdx{fold}; va=cv.valIdx{fold}; te=cv.testIdx{fold};
    trRows=[tr;tr+D.nSubjects];
    vaRows=[va;va+D.nSubjects];
    teRows=[te;te+D.nSubjects];
    trEars=[ones(numel(tr),1);2*ones(numel(tr),1)];
    vaEars=[ones(numel(va),1);2*ones(numel(va),1)];
    teEars=[ones(numel(te),1);2*ones(numel(te),1)];
    fprintf('\n========== FOLD %d / %d ==========\n',fold,cfg.nFolds);

    % INPUT SELECTION ONLY: train-only PCA of raw K=10 spatial maps.
    pc=double(D.pcaMaps(tr,:,:));
    pc=bsxfun(@minus,pc,mean(pc,1));
    pcPool=reshape(permute(pc,[1 3 2]),[],D.nDirs);
    cov64=pcPool.'*pcPool;
    cov64=(cov64+cov64.')/2;
    [U64,eigVals]=eig(cov64,'vector');
    [~,principalIndex]=max(real(eigVals));
    scores=reshape(pcPool*U64(:,principalIndex),numel(tr),D.nCandidates);
    pcaVariance=var(scores,0,1).';
    [~,order]=sort(pcaVariance,'descend');
    chosen=zeros(max(cfg.bandCounts),1);
    count=0;
    for k=1:numel(order)
        candidate=order(k);
        if count==0 || all(abs(D.inputFreqHz(candidate)- ...
                D.inputFreqHz(chosen(1:count)))>=cfg.minSpacingHz)
            count=count+1;
            chosen(count)=candidate;
            if count==numel(chosen),break;end
        end
    end
    assert(count==max(cfg.bandCounts),'Not enough separated frequency bins.');

    % Every target statistic is fitted on TRAIN subjects ONLY.
    meanDbByEar=zeros(2,D.nOutput,'single');
    meanLinearByEar=zeros(2,D.nOutput,'single');
    meanDbByEar(1,:)=mean(D.Ydb(tr,:),1);
    meanDbByEar(2,:)=mean(D.Ydb(tr+D.nSubjects,:),1);
    meanLinearByEar(1,:)=mean(D.Y(tr,:),1);
    meanLinearByEar(2,:)=mean(D.Y(tr+D.nSubjects,:),1);
    linearScale=single(max(sqrt(mean(double(D.Y(trRows,:)).^2,'all')),1e-6));

    for nBands=cfg.bandCounts
        selected=sort(chosen(1:nBands));  % Freq ascending in EVERY sample.
        selectedHz=D.inputFreqHz(selected);
        selectedBins=D.inputFFTbins(selected);
        nInputs=5*nBands+1;
        X3=zeros(D.nSubjects,2,nInputs,'single');
        for b=1:nBands
            X3(:,:,(b-1)*5+(1:5))=reshape( ...
                D.vmfFeatures(:,selected(b),:,:),D.nSubjects,2,5);
        end
        X3(:,1,end)=0;
        X3(:,2,end)=1;
        Xall=reshape(X3,D.nSubjects*2,nInputs);
        assert(isequal(Xall(1,1:5), ...
            reshape(D.vmfFeatures(1,selected(1),1,:),1,5)) && ...
            Xall(1,end)==0 && Xall(D.nSubjects+1,end)==1, ...
            'vMF features / ear index are not in the required order.');
        meanX=mean(double(Xall(trRows,:)),1);
        stdX=max(std(double(Xall(trRows,:)),0,1),1e-6);
        Xtr=single((double(Xall(trRows,:))-meanX)./stdX);
        Xva=single((double(Xall(vaRows,:))-meanX)./stdX);
        Xte=single((double(Xall(teRows,:))-meanX)./stdX);
        assert(all(isfinite(Xtr(:))) && all(isfinite(Xva(:))) && ...
            all(isfinite(Xte(:))), 'Nonfinite normalized vMF features.');
        fprintf('Fold %d | Top %d input Hz: %s\n',fold,nBands, ...
            mat2str(round(selectedHz(:).')));

        % All variants share exactly the same input tensor and test rows.
        for variantIndex=1:numel(cfg.variants)
            variant=cfg.variants{variantIndex};
            folder=fullfile(cfg.outDir,['Variant_' variant],sprintf('N%d',nBands));
            if ~isfolder(folder),mkdir(folder);end
            modelFile=fullfile(folder,sprintf('fold_%d.mat',fold));
            if isfile(modelFile)
                fprintf('Skipping already-trained %s Top%d fold %d\n', ...
                    variant,nBands,fold);
                continue;
            end
            isCNN=ismember(variant,{'C','D'});
            isResidual=ismember(variant,{'B','C','D'});
            isCombined=strcmp(variant,'D');
            if isResidual
                offsetTrain=meanDbByEar(trEars,:);
                offsetVal=meanDbByEar(vaEars,:);
                offsetTest=meanDbByEar(teEars,:);
            else
                offsetTrain=zeros(numel(trRows),D.nOutput,'single');
                offsetVal=zeros(numel(vaRows),D.nOutput,'single');
                offsetTest=zeros(numel(teRows),D.nOutput,'single');
            end
            Ttr=(D.Ydb(trRows,:)-offsetTrain)/cfg.dbScale;
            Tva=(D.Ydb(vaRows,:)-offsetVal)/cfg.dbScale;
            assert(all(isfinite(Ttr(:))) && all(isfinite(Tva(:))), ...
                'Invalid dB training targets.');
            layers=iBuildModel(nInputs,D.nOutput,D.nDirs,D.nFreq,cfg,isCNN);
            rng(cfg.seed+1000*fold+100*nBands+variantIndex,'twister');
            net=dlnetwork(layers);
            iSmokeCheck(net,nInputs,D,cfg,isCNN,useGPU);
            fprintf('Training %s Top%d fold%d (%s, %d inputs)...\n', ...
                variant,nBands,fold,iIf(isCNN,'CNN','MLP'),nInputs);
            tic;
            [net,history]=iTrain(net,Xtr,Ttr,Xva,Tva, ...
                offsetTrain,offsetVal,D.Ydb(trRows,:),D.Ydb(vaRows,:), ...
                cfg,linearScale,isCNN,isCombined,useGPU);
            history.elapsedSeconds=toc;
            predictedNorm=iPredictFlat(net,Xte,cfg.batchSize,D,isCNN,useGPU);
            predictedDb=single(predictedNorm*cfg.dbScale+offsetTest);
            predictedMagnitude=single(10.^(double(predictedDb)/20));
            assert(isequal(size(predictedMagnitude),[numel(teRows),D.nOutput]) && ...
                all(isfinite(predictedMagnitude(:))) && ...
                all(predictedMagnitude(:)>0), ...
                'Invalid final full-band magnitude shape/values.');

            F.version=spec.version;
            F.variant=variant;
            F.nBands=nBands;
            F.fold=fold;
            F.trainIDs=D.subjectIDs(tr);
            F.valIDs=D.subjectIDs(va);
            F.testIDs=D.subjectIDs(te);
            F.inputHz=selectedHz;
            F.inputBins=selectedBins;
            F.outputFreqBins=D.freqBins;
            F.nDirs=D.nDirs;
            F.nFreq=D.nFreq;
            F.nOutput=D.nOutput;
            F.predictedDb=predictedDb;  % Test subjects, ear 1 then ear 2.
            F.predictedMagnitude=predictedMagnitude;
            F.meanDbByEar=meanDbByEar;
            F.meanLinearByEar=meanLinearByEar;
            F.net=net;
            F.meanX=single(meanX);
            F.stdX=single(stdX);
            F.dbScale=cfg.dbScale;
            F.dbFloor=cfg.dbFloor;
            F.isResidual=isResidual;
            F.isCNN=isCNN;
            F.linearScale=linearScale;
            F.trainingHistory=history;
            F.inputSelectionVariance=single(pcaVariance);
            F.inputCandidateHz=D.inputFreqHz;
            save(modelFile,'F','-v7.3');
            fprintf('Saved %s Top%d fold%d | best val loss %.5f | epoch %d\n', ...
                variant,nBands,fold,history.bestVal,history.bestEpoch);
            clear F net layers history predictedNorm predictedDb predictedMagnitude ...
                Ttr Tva offsetTrain offsetVal offsetTest
        end
        clear X3 Xall Xtr Xva Xte meanX stdX selected selectedHz selectedBins
    end
    clear tr va te trRows vaRows teRows trEars vaEars teEars ...
        meanDbByEar meanLinearByEar linearScale pc pcPool cov64 U64 ...
        eigVals principalIndex scores pcaVariance order chosen count
end

%% ===== SECTION 2: EVALUATE ALL VARIANTS ON UNSEEN SUBJECTS =====
% IMPORTANT: MAE/RMSE are evaluated on the SAME subject-disjoint test folds.
% Two different mean baselines are provided (optimal in linear and dB space).
% Spatial correlation is computed over the 64 directions per frequency.
% Metrics include full-band RMSE and RMSE in selected frequency regions.

results=struct();
variantNames=cfg.variants;
for nBands=cfg.bandCounts
    for v=1:numel(variantNames)
        variant=variantNames{v};
        name=sprintf('%s_N%d',variant,nBands);
        accum=iEmptyMetrics(D.nFreq);
        seen=false(D.nSubjects,1);
        for fold=cfg.foldsToCompare
            modelFile=fullfile(cfg.outDir,['Variant_' variant], ...
                sprintf('N%d',nBands),sprintf('fold_%d.mat',fold));
            assert(isfile(modelFile),'Missing %s N%d fold%d. Train it.', ...
                variant,nBands,fold);
            A=load(modelFile,'F');F=A.F;
            te=cv.testIdx{fold};
            assert(F.version==spec.version && strcmp(F.variant,variant) && ...
                F.nBands==nBands && F.fold==fold && ...
                isequal(F.trainIDs(:),D.subjectIDs(cv.trainIdx{fold})) && ...
                isequal(F.valIDs(:),D.subjectIDs(cv.valIdx{fold})) && ...
                isequal(F.testIDs(:),D.subjectIDs(te)) && ...
                F.nOutput==D.nOutput && F.nDirs==D.nDirs && ...
                F.nFreq==D.nFreq, ...
                'Incompatible model or subject split during evaluation.');
            assert(~any(seen(te)),'Duplicate test subjects!');
            seen(te)=true;
            rows=[te;te+D.nSubjects];
            ears=[ones(numel(te),1);2*ones(numel(te),1)];
            pred=double(F.predictedMagnitude);
            target=double(D.Y(rows,:));
            predDb=double(F.predictedDb);
            targetDb=double(D.Ydb(rows,:));
            avgLin=double(F.meanLinearByEar(ears,:));
            avgDb=double(F.meanDbByEar(ears,:));
            assert(isequal(size(pred),size(target)) && ...
                all(isfinite(pred(:))) && all(pred(:)>0), ...
                'Invalid stored prediction.');
            accum=iAccumulateMetrics(accum,pred,target,predDb,targetDb, ...
                avgLin,avgDb,D.nDirs,D.nFreq);
            clear A F pred target predDb targetDb avgLin avgDb rows ears te
        end
        R=iFinalizeMetrics(accum,D.freqHz);
        R.nSubjects=nnz(seen);
        R.nFolds=numel(cfg.foldsToCompare);
        R.variant=variant;
        R.nBands=nBands;
        results.(name)=R;
        fprintf('%s | test subjects=%d | linear %.4f vs mean %.4f | ', ...
            name,R.nSubjects,R.rmseLinear,R.baselineLinear);
        fprintf('dB %.2f vs mean %.2f | spatial r=%.3f | 2-10k %.2f dB\n', ...
            R.rmseDb,R.baselineDb,R.spatialCorrelation, ...
            R.bands.k2to10.rmseDb);
    end
end
results.freqHz=D.freqHz;
results.folds=cfg.foldsToCompare(:);
results.description={ ...
    'A: MLP direct absolute dB'; ...
    'B: MLP direct residual dB'; ...
    'C: frequency CNN direct residual dB'; ...
    'D: frequency CNN residual combined dB+linear+slope loss'};
save(fullfile(cfg.outDir,'comparison_all.mat'),'results','-v7.3');

iPlotComparison(results,D,cfg);

% Small CSV summary suitable for thesis tables or external plotting.
rowsOut={};
for nBands=cfg.bandCounts
    for v=1:numel(cfg.variants)
        key=sprintf('%s_N%d',cfg.variants{v},nBands);
        R=results.(key);
        rowsOut(end+1,:)={cfg.variants{v},nBands,R.nSubjects, ...
            R.rmseLinear,R.baselineLinear,R.rmseDb,R.baselineDb, ...
            R.spatialCorrelation,R.bands.k2to10.rmseDb, ...
            R.bands.k10to18.rmseDb,R.bands.k18toNyquist.rmseDb}; %#ok<AGROW>
    end
end
T=cell2table(rowsOut,'VariableNames', ...
    {'Variant','TopN','TestSubjects','RMSE_linear','Mean_linear', ...
     'RMSE_dB','Mean_dB','SpatialPearsonR','RMSE_dB_2to10k', ...
     'RMSE_dB_10to18k','RMSE_dB_18kToNyquist'});
writetable(T,fullfile(cfg.outDir,'comparison_all.csv'));
disp(T);

%% ===== SECTION 3: ONE TEST SUBJECT / ONE FREQUENCY, ALL VARIANTS =====
subjectIndex=find(D.subjectIDs==cfg.vizSubjectID,1);
assert(~isempty(subjectIndex),'Visualization subject ID missing.');
fold=cv.foldID(subjectIndex);
[~,freqIndex]=min(abs(D.freqHz-cfg.vizFreqHz));
colRange=(freqIndex-1)*D.nDirs+(1:D.nDirs);
assert(ismember(cfg.vizEar,1:2),'vizEar must be 1 or 2.');
assert(ismember(cfg.vizNbands,cfg.bandCounts),'vizNbands must be Top10 or Top20.');
te=cv.testIdx{fold};
baseRow=subjectIndex+(cfg.vizEar-1)*D.nSubjects;
original=double(D.Y(baseRow,colRange)).';
preds=cell(numel(cfg.variants),1);
labels=cell(numel(cfg.variants),1);
meanLin=[];
for v=1:numel(cfg.variants)
    variant=cfg.variants{v};
    modelFile=fullfile(cfg.outDir,['Variant_' variant], ...
        sprintf('N%d',cfg.vizNbands),sprintf('fold_%d.mat',fold));
    assert(isfile(modelFile),'Cannot visualize until all variants are trained.');
    A=load(modelFile,'F');F=A.F;
    idx=find(F.testIDs==cfg.vizSubjectID,1);
    assert(~isempty(idx),'Subject not in this model test fold.');
    row=idx+(cfg.vizEar-1)*numel(te);
    preds{v}=double(F.predictedMagnitude(row,colRange)).';
    labels{v}=sprintf('%s | RMSE %.3f',variant, ...
        sqrt(mean((preds{v}-original).^2)));
    if isempty(meanLin)
        meanLin=double(F.meanLinearByEar(cfg.vizEar,colRange)).';
    end
    clear A F
end
tri=convhull(D.dirs);
allMaps=[original,meanLin,cell2mat(preds.')];
limits=[min(allMaps(:)) max(allMaps(:))];
if limits(2)<=limits(1),limits(2)=limits(1)+1e-6;end
figure('Color','w','Position',[50 50 1500 800], ...
    'Name','A-D reconstruction maps / one held-out subject');
t=tiledlayout(2,3,'TileSpacing','compact');
allVectors=[{original},{meanLin},preds.'];
allNames=[{'SOFA / SH ground truth'},{'Train-ear linear mean'},labels.'];
for p=1:6
    ax=nexttile(t);
    trisurf(tri,D.dirs(:,1),D.dirs(:,2),D.dirs(:,3),allVectors{p}, ...
        'Parent',ax,'FaceColor','interp','EdgeColor','none');
    axis(ax,'equal','off');view(ax,35,20);clim(ax,limits);
    colorbar(ax);title(ax,allNames{p},'Interpreter','none');
end
colormap(gcf,turbo);
sgtitle(t,sprintf('Held-out HRTF | subject %d | ear %d | %.1f Hz | Top%d', ...
    cfg.vizSubjectID,cfg.vizEar,D.freqHz(freqIndex),cfg.vizNbands));

%% ===== LOCAL FUNCTIONS =====
function out=iIf(test,a,b)
if test,out=a;else,out=b;end
end

function layers=iBuildModel(nInputs,nOutput,nDirs,nFreq,cfg,isCNN)
% Output of MLP: CB -> [131136,batch].
% Output of CNN: SCB -> [2049,64,batch], where S is frequency.
if ~isCNN
    layers=[
        featureInputLayer(nInputs,'Normalization','none','Name','vmf_ear')
        fullyConnectedLayer(cfg.mlpWidth,'Name','fc1')
        reluLayer('Name','relu1')
        dropoutLayer(cfg.dropoutRate,'Name','drop1')
        fullyConnectedLayer(cfg.mlpWidth,'Name','fc2')
        reluLayer('Name','relu2')
        fullyConnectedLayer(cfg.mlpHeadWidth,'Name','fc3')
        reluLayer('Name','relu3')
        fullyConnectedLayer(nOutput,'Name','fullband_64x2049')
    ];
else
    assert(nFreq==2049 && nDirs==64 && cfg.cnnSeedFreq==128, ...
        'CNN shape configuration requires 128 -> 256 -> 512 -> 1024 -> 2049.');
    seedLen=cfg.cnnSeedFreq;
    seedChannels=cfg.cnnSeedChannels;
    % Local function converts CB -> SCB, preserving autodiff and batch.
    layers=[
        featureInputLayer(nInputs,'Normalization','none','Name','vmf_ear')
        fullyConnectedLayer(cfg.mlpWidth,'Name','encode1')
        reluLayer('Name','encode_relu')
        fullyConnectedLayer(seedLen*seedChannels,'Name','learned_seed')
        functionLayer(@(X)hrtf_vmf_seed_reshape(X,seedLen,seedChannels), ...
            'Formattable',true,'Name','seed_to_frequency_grid')
        transposedConv1dLayer(4,cfg.cnnWidth,'Stride',2, ...
            'Cropping','same','Name','up_256')
        reluLayer('Name','up_relu1')
        transposedConv1dLayer(4,cfg.cnnWidth,'Stride',2, ...
            'Cropping','same','Name','up_512')
        reluLayer('Name','up_relu2')
        transposedConv1dLayer(4,cfg.cnnWidth,'Stride',2, ...
            'Cropping','same','Name','up_1024')
        reluLayer('Name','up_relu3')
        % EXACT output length: (1024-1)*2 + 3 = 2049, cropping 0.
        transposedConv1dLayer(3,cfg.cnnWidth,'Stride',2, ...
            'Cropping',0,'Name','up_2049')
        reluLayer('Name','up_relu4')
        convolution1dLayer(5,cfg.cnnWidth,'Padding','same', ...
            'Name','spectral_refine')
        reluLayer('Name','refine_relu')
        convolution1dLayer(1,nDirs,'Padding','same', ...
            'Name','directions_64')
    ];
end
end

function iSmokeCheck(net,nInputs,D,cfg,isCNN,useGPU)
% Check size and differentiation BEFORE spending time training.
x=zeros(nInputs,2,'single');
if useGPU,x=gpuArray(x);end
dlX=dlarray(x,'CB');
Y=predict(net,dlX);
if isCNN
    assert(isequal(size(Y),[D.nFreq,D.nDirs,2]), ...
        'CNN must output [2049,64,batch]. Check the reshape/upsampling layers.');
else
    assert(isequal(size(Y),[D.nOutput,2]), ...
        'MLP must output [131136,batch].');
end
assert(all(isfinite(gather(extractdata(Y))),'all'), ...
    'Model initialization produced nonfinite outputs.');
end

function [bestNet,history]=iTrain(net,Xtr,Ttr,Xva,Tva, ...
    offTr,offVa,dbTr,dbVa,cfg,linearScale,isCNN,isCombined,useGPU)
% Same fixed train/val sets in every variant; no access to test subjects.
% All targets Ttr/Tva are normalized dB (absolute or train-mean residual).
nTrain=size(Xtr,1);
trLoss=zeros(cfg.maxEpochs,1);
valLoss=zeros(cfg.maxEpochs,1);
trDb=zeros(cfg.maxEpochs,1);
valDb=zeros(cfg.maxEpochs,1);
trLin=zeros(cfg.maxEpochs,1);
valLin=zeros(cfg.maxEpochs,1);
trSlope=zeros(cfg.maxEpochs,1);
valSlope=zeros(cfg.maxEpochs,1);
avgGrad=[];avgSqGrad=[];iteration=0;
bestLoss=inf;bestEpoch=0;bestNet=net;badEpochs=0;
for epoch=1:cfg.maxEpochs
    shuffled=randperm(nTrain);
    weightedLoss=0;weightedDb=0;weightedLin=0;weightedSlope=0;
    for st=1:cfg.batchSize:nTrain
        idx=shuffled(st:min(st+cfg.batchSize-1,nTrain));
        [dlX,dlT,dlOffset,dlActual]=iBatch(Xtr,Ttr,offTr,dbTr, ...
            idx,isCNN,cfg,useGPU);
        [gradients,lossValue,parts]=dlfeval(@iModelGradients,net, ...
            dlX,dlT,dlOffset,dlActual,isCNN,isCombined,cfg,linearScale);
        iteration=iteration+1;
        [net,avgGrad,avgSqGrad]=adamupdate(net,gradients,avgGrad,avgSqGrad, ...
            iteration,cfg.learnRate);
        n=numel(idx);
        weightedLoss=weightedLoss+n*double(gather(extractdata(lossValue)));
        weightedDb=weightedDb+n*double(gather(extractdata(parts(1))));
        weightedLin=weightedLin+n*double(gather(extractdata(parts(2))));
        weightedSlope=weightedSlope+n*double(gather(extractdata(parts(3))));
    end
    trLoss(epoch)=weightedLoss/nTrain;
    trDb(epoch)=weightedDb/nTrain;
    trLin(epoch)=weightedLin/nTrain;
    trSlope(epoch)=weightedSlope/nTrain;
    [valLoss(epoch),valDb(epoch),valLin(epoch),valSlope(epoch)]= ...
        iValidation(net,Xva,Tva,offVa,dbVa,cfg,linearScale, ...
            isCNN,isCombined,useGPU);
    assert(isfinite(valLoss(epoch)), ...
        'Nonfinite validation loss; check learning rate and data.');
    if valLoss(epoch)<bestLoss-cfg.minDelta
        bestLoss=valLoss(epoch);bestEpoch=epoch;
        bestNet=net;badEpochs=0;
    else
        badEpochs=badEpochs+1;
    end
    if epoch==1 || mod(epoch,10)==0 || badEpochs>=cfg.validationPatience
        fprintf('  epoch %3d | train %.5f | val %.5f | best %3d | idle %2d\n', ...
            epoch,trLoss(epoch),valLoss(epoch),bestEpoch,badEpochs);
    end
    if badEpochs>=cfg.validationPatience
        break;
    end
end
history.epochs=(1:epoch).';
history.trainLoss=trLoss(1:epoch);
history.valLoss=valLoss(1:epoch);
history.trainDb=trDb(1:epoch);
history.valDb=valDb(1:epoch);
history.trainLinear=trLin(1:epoch);
history.valLinear=valLin(1:epoch);
history.trainSlope=trSlope(1:epoch);
history.valSlope=valSlope(1:epoch);
history.bestEpoch=bestEpoch;
history.bestVal=bestLoss;
end

function [dlX,dlT,dlOffset,dlActual]=iBatch(X,T,offset,db,idx,isCNN,cfg,useGPU)
% Centralized, fully checked shape logic; both train and validation use it.
n=numel(idx);
x=single(X(idx,:).');
if isCNN
    target=permute(reshape(single(T(idx,:).'),[64,2049,n]),[2 1 3]);
    mDb=permute(reshape(single(offset(idx,:).'),[64,2049,n]),[2 1 3]);
    actual=permute(reshape(single(db(idx,:).'),[64,2049,n]),[2 1 3]);
    outputFmt='SCB';
else
    target=single(T(idx,:).');
    mDb=single(offset(idx,:).');
    actual=single(db(idx,:).');
    outputFmt='CB';
end
if useGPU
    x=gpuArray(x);target=gpuArray(target);
    mDb=gpuArray(mDb);actual=gpuArray(actual);
end
dlX=dlarray(x,'CB');
dlT=dlarray(target,outputFmt);
dlOffset=dlarray(mDb,outputFmt);
dlActual=dlarray(actual,outputFmt);
assert(numel(dlActual)>0 && all(isfinite(X(idx,:)),'all'), ...
    'Invalid batch.');
end

function [gradients,loss,parts]=iModelGradients(net,dlX,dlT, ...
    dlOffset,dlActual,isCNN,isCombined,cfg,linearScale)
Y=forward(net,dlX);
[loss,parts]=iLoss(Y,dlT,dlOffset,dlActual, ...
    isCNN,isCombined,cfg,linearScale);
% Apply a small weight-only L2 term (without changing the reported data loss).
reg=0;
for p=1:height(net.Learnables)
    if strcmp(char(net.Learnables.Parameter(p)),'Weights')
        w=net.Learnables.Value{p};
        reg=reg+sum(w.^2,'all');
    end
end
gradients=dlgradient(loss+cfg.l2*reg,net.Learnables);
end

function [loss,parts]=iLoss(Y,T,offset,actual,isCNN,isCombined,cfg,linearScale)
% Equivalent dB MSE for A/B/C. D adds two controlled regularizers.
error=Y-T;
lossDb=mean(error.^2,'all');
lossLinear=0*lossDb;
lossSlope=0*lossDb;
if isCombined
    predictionDb=Y*cfg.dbScale+offset;
    % Positivity is GUARANTEED by the dB -> magnitude transform.
    predMagnitude=10.^(predictionDb/20);
    realMagnitude=10.^(actual/20);
    lossLinear=mean(((predMagnitude-realMagnitude)/linearScale).^2,'all');
    if isCNN
        % Shape is [frequency,direction,batch]. Penalize MISMATCH in slopes.
        delta=error(2:end,:,:)-error(1:end-1,:,:);
    else
        error3=permute(reshape(stripdims(error),[64,2049,size(error,2)]), ...
            [2 1 3]);
        delta=error3(2:end,:,:)-error3(1:end-1,:,:);
    end
    lossSlope=mean(delta.^2,'all');
end
loss=lossDb+cfg.lambdaLinear*lossLinear+cfg.lambdaSlope*lossSlope;
parts=[lossDb;lossLinear;lossSlope];
end

function [loss,dbLoss,linLoss,slopeLoss]=iValidation(net,X,T,offset,db, ...
    cfg,linearScale,isCNN,isCombined,useGPU)
acc=[0 0 0 0];nSamples=size(X,1);
for st=1:cfg.validationBatchSize:nSamples
    idx=st:min(st+cfg.validationBatchSize-1,nSamples);
    [dlX,dlT,dlOffset,dlActual]=iBatch(X,T,offset,db, ...
        idx,isCNN,cfg,useGPU);
    Y=predict(net,dlX);
    [ls,parts]=iLoss(Y,dlT,dlOffset,dlActual, ...
        isCNN,isCombined,cfg,linearScale);
    a=double(gather(extractdata([ls;parts])));
    acc=acc+numel(idx)*reshape(a,1,4);
end
acc=acc/nSamples;
loss=acc(1);dbLoss=acc(2);linLoss=acc(3);slopeLoss=acc(4);
end

function flat=iPredictFlat(net,X,batchSize,D,isCNN,useGPU)
n=size(X,1);
flat=zeros(n,D.nOutput,'single');
for st=1:batchSize:n
    idx=st:min(st+batchSize-1,n);
    x=single(X(idx,:).');
    if useGPU,x=gpuArray(x);end
    Y=single(gather(extractdata(predict(net,dlarray(x,'CB')))));
    if isCNN
        assert(isequal(size(Y),[D.nFreq,D.nDirs,numel(idx)]), ...
            'CNN output mismatch.');
        Yflat=reshape(permute(Y,[2 1 3]),[D.nOutput,numel(idx)]).';
    else
        assert(isequal(size(Y),[D.nOutput,numel(idx)]), ...
            'MLP output mismatch.');
        Yflat=Y.';
    end
    flat(idx,:)=Yflat;
end
end

function accum=iEmptyMetrics(nFreq)
accum.sseLin=zeros(nFreq,1);
accum.sseDb=zeros(nFreq,1);
accum.meanLin=zeros(nFreq,1);
accum.meanDb=zeros(nFreq,1);
accum.corrSum=zeros(nFreq,1);
accum.corrCount=zeros(nFreq,1);
accum.nExamples=0;
end

function a=iAccumulateMetrics(a,pred,truth,predDb,truthDb, ...
    meanLin,meanDb,nDirs,nFreq)
p=reshape(pred,[],nDirs,nFreq);
t=reshape(truth,[],nDirs,nFreq);
pd=reshape(predDb,[],nDirs,nFreq);
td=reshape(truthDb,[],nDirs,nFreq);
ml=reshape(meanLin,[],nDirs,nFreq);
md=reshape(meanDb,[],nDirs,nFreq);
a.sseLin=a.sseLin+reshape(sum(sum((p-t).^2,1),2),[],1);
a.sseDb=a.sseDb+reshape(sum(sum((pd-td).^2,1),2),[],1);
a.meanLin=a.meanLin+reshape(sum(sum((ml-t).^2,1),2),[],1);
a.meanDb=a.meanDb+reshape(sum(sum((md-td).^2,1),2),[],1);
centerP=p-mean(p,2);centerT=t-mean(t,2);
numer=sum(centerP.*centerT,2);
denom=sqrt(sum(centerP.^2,2).*sum(centerT.^2,2));
valid=denom>1e-12;
r=zeros(size(numer));r(valid)=numer(valid)./denom(valid);
a.corrSum=a.corrSum+reshape(sum(r,1),[],1);
a.corrCount=a.corrCount+reshape(sum(valid,1),[],1);
a.nExamples=a.nExamples+size(pred,1);
end

function r=iFinalizeMetrics(a,freqHz)
nDirs=64;
r.rmseLinear=sqrt(sum(a.sseLin)/(a.nExamples*nDirs*numel(freqHz)));
r.rmseDb=sqrt(sum(a.sseDb)/(a.nExamples*nDirs*numel(freqHz)));
r.baselineLinear=sqrt(sum(a.meanLin)/(a.nExamples*nDirs*numel(freqHz)));
r.baselineDb=sqrt(sum(a.meanDb)/(a.nExamples*nDirs*numel(freqHz)));
r.linearByFreq=sqrt(a.sseLin/(a.nExamples*nDirs));
r.dbByFreq=sqrt(a.sseDb/(a.nExamples*nDirs));
r.meanLinearByFreq=sqrt(a.meanLin/(a.nExamples*nDirs));
r.meanDbByFreq=sqrt(a.meanDb/(a.nExamples*nDirs));
r.spatialCorrelation=sum(a.corrSum)/max(sum(a.corrCount),1);
r.spatialCorrelationByFreq=a.corrSum./max(a.corrCount,1);
r.spatialCorrelationByFreq(a.corrCount==0)=NaN;
mask=struct('below2k',freqHz<2000, ...
    'k2to10',freqHz>=2000 & freqHz<10000, ...
    'k10to18',freqHz>=10000 & freqHz<18000, ...
    'k18toNyquist',freqHz>=18000);
keys=fieldnames(mask);
for j=1:numel(keys)
    m=mask.(keys{j});
    if any(m)
        r.bands.(keys{j}).rmseDb=sqrt(sum(a.sseDb(m))/ ...
            (a.nExamples*nDirs*nnz(m)));
        r.bands.(keys{j}).baselineDb=sqrt(sum(a.meanDb(m))/ ...
            (a.nExamples*nDirs*nnz(m)));
        r.bands.(keys{j}).rmseLinear=sqrt(sum(a.sseLin(m))/ ...
            (a.nExamples*nDirs*nnz(m)));
    else
        r.bands.(keys{j}).rmseDb=NaN;
        r.bands.(keys{j}).baselineDb=NaN;
        r.bands.(keys{j}).rmseLinear=NaN;
    end
end
end

function iPlotComparison(results,D,cfg)
for metricIndex=1:3
    switch metricIndex
        case 1
            field='dbByFreq';meanField='meanDbByFreq';
            yName='RMSE (dB magnitude)';fName='comparison_dB.png';
        case 2
            field='linearByFreq';meanField='meanLinearByFreq';
            yName='RMSE (linear magnitude)';fName='comparison_linear.png';
        otherwise
            field='spatialCorrelationByFreq';meanField='';
            yName='Spatial Pearson r';fName='comparison_spatial_correlation.png';
    end
    f=figure('Color','w','Name',yName);
    ax=axes(f);hold(ax,'on');
    for nBands=cfg.bandCounts
        for v=1:numel(cfg.variants)
            key=sprintf('%s_N%d',cfg.variants{v},nBands);
            plot(ax,D.freqHz,results.(key).(field),'LineWidth',1.2, ...
                'DisplayName',sprintf('%s / Top %d',cfg.variants{v},nBands));
        end
    end
    if metricIndex~=3
        first=sprintf('A_N%d',cfg.bandCounts(1));
        plot(ax,D.freqHz,results.(first).(meanField), ...
            'k--','LineWidth',1.5,'DisplayName','Train-ear mean baseline');
    else
        ylim(ax,[-1,1]);
    end
    xlabel(ax,'Frequency (Hz)');ylabel(ax,yName);
    title(ax,'Unseen subjects | 6-fold CV | A/B/C/D vs mean HRTF');
    legend(ax,'Location','best');grid(ax,'on');
    xlim(ax,[D.freqHz(1),D.freqHz(end)]);
    saveas(f,fullfile(cfg.outDir,fName));
end
end

function Y=hrtf_vmf_seed_reshape(X,nFreq,nChannels)
%HRTF_VMF_SEED_RESHAPE Differentiable CB -> SCB adapter for frequency CNN.
% Keep this .m file on the MATLAB path, next to the training script.
% Explicit formatting works across the R2026a FunctionLayer behavior change.
% X: [nFreq*nChannels, batch], format CB.
% Y: [nFreq, nChannels, batch], format SCB.
assert(size(X,1)==nFreq*nChannels, ...
    'Frequency CNN seed has an incompatible number of features.');
nBatch=size(X,2);
Y=dlarray(reshape(stripdims(X),[nFreq,nChannels,nBatch]),'SCB');
end

