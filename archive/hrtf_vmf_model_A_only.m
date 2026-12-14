%% HRTF ALL-IN-ONE: MODEL A ONLY (standalone MATLAB script)
% Direct MLP prediction of ABSOLUTE full-band HRTF magnitude in dB.
%
% Input: 10 or 20 frequency-sorted K=1 vMF vectors, 5 features each,
%        plus ear ID (0 = left; 1 = right), i.e. 51 / 101 features.
% Output: 2049 FFT bins x 64 directions = 131136 predicted dB values.
%         No output PCA, no residual mean, no CNN, no auxiliary .m files.
% Input-frequency selection is train-only PCA on K=10 spatial maps, exactly
% as in the A/B/C/D comparison, for apples-to-apples model A results.
% Output is computed in ONE forward pass for each subject-ear sample.
%
% Requires Deep Learning Toolbox, plus your SOFAload and real_sh_matrix.
% Run section 0 once, then sections 1 (train), 2 (compare), 3 (visualize).
% Check first: cfg.foldsToTrain = 1; cfg.foldsToCompare = 1;
%              cfg.maxEpochs = 2; cfg.outDir = ..._smoke;
% For final 6-fold experiment restore cfg.maxEpochs=250 and a NEW outDir.
%
% Note: data / toolbox execution not available in this environment.

%% ===== SECTION 0: SETTINGS, DATA, SUBJECT-LEVEL SPLITS =====
clear; close all; clc;

cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.vmfFile = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=1_full.mat');
cfg.pcaFile = fullfile(cfg.rootDir,'results','vmf_subject_centered_pca', ...
    'subject_centered_pca.mat');
cfg.outDir = fullfile(cfg.rootDir,'results','vmf_fullband_A_only_v1');

cfg.bandCounts = [10 20];
cfg.inputRangeHz = [2000 10000];
cfg.minSpacingHz = 200;
cfg.nFolds = 6;
cfg.nValSubjects = 10;
cfg.seed = 42;
cfg.foldsToTrain = 1:6;
cfg.foldsToCompare = 1:6;

% Model A settings: direct MLP predicting absolute HRTF dB.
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
cfg.dropoutRate = 0.10;
cfg.vizSubjectID = 3;
cfg.vizEar = 1;
cfg.vizFreqHz = 5000;
cfg.vizNbands = 20;

assert(exist('dlnetwork','class')==8, 'Requires MATLAB Deep Learning Toolbox.');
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
    'vmf_fullband_A_B_C_D_v1','original_fullband_magnitude64.mat'), ...
    fullfile(cfg.rootDir,'results', ...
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
spec.version=1;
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
spec.dropoutRate=cfg.dropoutRate;
manifest=fullfile(cfg.outDir,'experiment_manifest.mat');
if isfile(manifest)
    A=load(manifest,'spec','cv');
    assert(isequaln(A.spec,spec) && isequaln(A.cv,cv), ...
        'Experiment settings differ from saved results: choose a NEW outDir.');
    clear A
else
    assert(isempty(dir(fullfile(cfg.outDir,'Top*'))), ...
        'Unmanifested model outputs already exist. Choose a fresh outDir.');
    save(manifest,'spec','cv','-v7.3');
end
fprintf('\nREADY: %d subjects, %d output bins x %d directions.\n', ...
    D.nSubjects,D.nFreq,D.nDirs);
fprintf('Train/val/test subject counts per fold: %d/%d/%d\n', ...
    numel(cv.trainIdx{1}),numel(cv.valIdx{1}),numel(cv.testIdx{1}));


%% ===== SECTION 1: TRAIN MODEL A, TOP 10 AND TOP 20 =====
for fold=cfg.foldsToTrain
    tr=cv.trainIdx{fold}; va=cv.valIdx{fold}; te=cv.testIdx{fold};
    trRows=[tr;tr+D.nSubjects];
    vaRows=[va;va+D.nSubjects];
    teRows=[te;te+D.nSubjects];
    fprintf('\n========== MODEL A | FOLD %d / %d ==========\n',fold,cfg.nFolds);

    % Identical input-frequency selection to the A/B/C/D experiment:
    % train-only PCA across raw K=10 spatial maps.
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

    % These means are ONLY evaluation baselines; A DOES NOT subtract means.
    meanDbByEar=zeros(2,D.nOutput,'single');
    meanLinearByEar=zeros(2,D.nOutput,'single');
    meanDbByEar(1,:)=mean(D.Ydb(tr,:),1);
    meanDbByEar(2,:)=mean(D.Ydb(tr+D.nSubjects,:),1);
    meanLinearByEar(1,:)=mean(D.Y(tr,:),1);
    meanLinearByEar(2,:)=mean(D.Y(tr+D.nSubjects,:),1);

    for nBands=cfg.bandCounts
        folder=fullfile(cfg.outDir,sprintf('Top%d',nBands));
        if ~isfolder(folder),mkdir(folder);end
        modelFile=fullfile(folder,sprintf('fold_%d.mat',fold));
        if isfile(modelFile)
            fprintf('Already trained Model A, Top%d, fold%d; skipping.\n', ...
                nBands,fold);
            continue;
        end
        selected=sort(chosen(1:nBands));  % Consistent ascending Hz order.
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
            'Unexpected vMF feature / ear ordering.');
        meanX=mean(double(Xall(trRows,:)),1);
        stdX=max(std(double(Xall(trRows,:)),0,1),1e-6);
        Xtr=single((double(Xall(trRows,:))-meanX)./stdX);
        Xva=single((double(Xall(vaRows,:))-meanX)./stdX);
        Xte=single((double(Xall(teRows,:))-meanX)./stdX);
        assert(all(isfinite(Xtr(:))) && all(isfinite(Xva(:))) && ...
            all(isfinite(Xte(:))), 'Nonfinite normalized inputs.');
        fprintf('A | Fold %d | Top %d input Hz: %s\n',fold,nBands, ...
            mat2str(round(selectedHz(:).')));

        % A predicts ABSOLUTE dB, not residuals. Same scales/settings as A
        % in the comparison script. Same seed: variantIndex=1 for model A.
        Ttr=D.Ydb(trRows,:)/cfg.dbScale;
        Tva=D.Ydb(vaRows,:)/cfg.dbScale;
        rng(cfg.seed+1000*fold+100*nBands+1,'twister');
        net=dlnetwork(iBuildMLP(nInputs,D.nOutput,cfg));
        iSmokeCheckMLP(net,nInputs,D,useGPU);
        tic;
        [net,history]=iTrainA(net,Xtr,Ttr,Xva,Tva,cfg,useGPU);
        history.elapsedSeconds=toc;
        predNorm=iPredictMLP(net,Xte,cfg.batchSize,D,useGPU);
        predDb=single(predNorm*cfg.dbScale);
        predLinear=single(10.^(double(predDb)/20));
        assert(isequal(size(predLinear),[numel(teRows),D.nOutput]) && ...
            all(isfinite(predLinear(:))) && all(predLinear(:)>0), ...
            'Predictions invalid.');

        F.version=spec.version;
        F.variant='A';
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
        F.predictedDb=predDb;
        F.predictedMagnitude=predLinear;
        F.meanDbByEar=meanDbByEar;
        F.meanLinearByEar=meanLinearByEar;
        F.net=net;
        F.meanX=single(meanX);
        F.stdX=single(stdX);
        F.dbScale=cfg.dbScale;
        F.dbFloor=cfg.dbFloor;
        F.trainingHistory=history;
        F.inputSelectionVariance=single(pcaVariance);
        F.inputCandidateHz=D.inputFreqHz;
        save(modelFile,'F','-v7.3');
        fprintf('Saved A Top%d fold%d | best val %.5f at epoch %d\n', ...
            nBands,fold,history.bestVal,history.bestEpoch);
        clear X3 Xall Xtr Xva Xte meanX stdX Ttr Tva net history F ...
            predNorm predDb predLinear selected selectedHz selectedBins
    end
    clear tr va te trRows vaRows teRows meanDbByEar meanLinearByEar ...
        pc pcPool cov64 U64 eigVals principalIndex scores pcaVariance ...
        order chosen count
end


%% ===== SECTION 2: COMPARE MODEL A (TOP 10 / TOP 20) =====

results = struct();

for nBands = cfg.bandCounts

    key = sprintf('A_N%d', nBands);
    accum = iEmptyMetrics(D.nFreq);
    seen = false(D.nSubjects, 1);

    for fold = cfg.foldsToCompare

        modelFile = fullfile(cfg.outDir, ...
            sprintf('Top%d', nBands), ...
            sprintf('fold_%d.mat', fold));

        assert(isfile(modelFile), ...
            'Missing A Top%d fold%d.', nBands, fold);

        S = load(modelFile, 'F');
        F = S.F;

        te = cv.testIdx{fold};

        assert(F.version == spec.version && ...
            strcmp(F.variant, 'A') && ...
            F.nBands == nBands && ...
            F.fold == fold && ...
            isequal(F.trainIDs(:), ...
                D.subjectIDs(cv.trainIdx{fold})) && ...
            isequal(F.valIDs(:), ...
                D.subjectIDs(cv.valIdx{fold})) && ...
            isequal(F.testIDs(:), D.subjectIDs(te)) && ...
            F.nOutput == D.nOutput && ...
            F.nDirs == D.nDirs && ...
            F.nFreq == D.nFreq, ...
            'Saved model incompatible with this run.');

        assert(~any(seen(te)), 'Repeated test subjects.');
        seen(te) = true;

        rows = [te; te + D.nSubjects];
        ears = [ones(numel(te),1); ...
                2 * ones(numel(te),1)];

        % Model predictions
        pred = double(F.predictedMagnitude);
        predDb = double(F.predictedDb);

        % Ground truth
        truth = double(D.Y(rows,:));
        truthDb = double(D.Ydb(rows,:));

        % Train-ear mean baselines
        avgLin = double(F.meanLinearByEar(ears,:));
        avgDb = double(F.meanDbByEar(ears,:));

        % Calculate all metrics
        accum = iAccumulateMetrics( ...
            accum, pred, truth, predDb, truthDb, ...
            avgLin, avgDb, D.nDirs, D.nFreq);

    end

    R = iFinalizeMetrics(accum, D.freqHz);

    R.nSubjects = nnz(seen);
    R.nFolds = numel(cfg.foldsToCompare);
    R.variant = 'A';
    R.nBands = nBands;

    results.(key) = R;

    fprintf('\nMODEL A | TOP %d\n', nBands);
    fprintf('Subjects: %d\n', R.nSubjects);
    fprintf('Linear RMSE: %.4f | Mean: %.4f\n', ...
        R.rmseLinear, R.baselineLinear);
    fprintf('dB RMSE: %.4f | Mean: %.4f\n', ...
        R.rmseDb, R.baselineDb);
    fprintf('Spatial correlation: %.4f\n', ...
        R.spatialCorrelation);
    fprintf('2-10 kHz dB RMSE: %.4f\n', ...
        R.bands.k2to10.rmseDb);

end

results.freqHz = D.freqHz;
results.folds = cfg.foldsToCompare(:);

save(fullfile(cfg.outDir, 'comparison_A.mat'), ...
    'results', '-v7.3');


% ===== PLOT 1: LINEAR MAGNITUDE RMSE =====
% Same RMSE definition as in spatial visualization,
% averaged across test subjects, ears and 64 directions.

fig1 = figure('Color','w', ...
    'Name','Model A - Linear Magnitude RMSE');

hold on;

for nBands = cfg.bandCounts

    R = results.(sprintf('A_N%d', nBands));

    plot(D.freqHz/1000, R.linearByFreq, ...
        'LineWidth', 1.8, ...
        'DisplayName', sprintf('Model A - Top %d', nBands));
end

R0 = results.(sprintf('A_N%d', cfg.bandCounts(1)));

plot(D.freqHz/1000, R0.meanLinearByFreq, ...
    'k--', 'LineWidth', 1.6, ...
    'DisplayName', 'Mean HRTF');

xlabel('Frequency (kHz)');
ylabel('RMSE (linear magnitude)');
title('Model A | Linear RMSE | Unseen Subjects');

legend('Location','best');
grid on;
xlim([0 max(D.freqHz)/1000]);

saveas(fig1, fullfile(cfg.outDir, ...
    'comparison_A_linear_RMSE.png'));


% ===== PLOT 2: dB MAGNITUDE RMSE =====

fig2 = figure('Color','w', ...
    'Name','Model A - dB RMSE');

hold on;

for nBands = cfg.bandCounts

    R = results.(sprintf('A_N%d', nBands));

    plot(D.freqHz/1000, R.dbByFreq, ...
        'LineWidth', 1.8, ...
        'DisplayName', sprintf('Model A - Top %d', nBands));
end

plot(D.freqHz/1000, R0.meanDbByFreq, ...
    'k--', 'LineWidth', 1.6, ...
    'DisplayName', 'Mean HRTF');

xlabel('Frequency (kHz)');
ylabel('RMSE (dB)');
title('Model A | dB RMSE | Unseen Subjects');

legend('Location','best');
grid on;
xlim([0 max(D.freqHz)/1000]);

saveas(fig2, fullfile(cfg.outDir, ...
    'comparison_A_dB_RMSE.png'));


% ===== PLOT 3: COMBINED RMSE COMPARISON =====

fig3 = figure('Color','w', ...
    'Name','Model A - RMSE Comparison', ...
    'Position',[100 100 1300 500]);

t = tiledlayout(fig3,1,2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

% --- Linear magnitude ---
ax1 = nexttile(t);
hold(ax1,'on');

for nBands = cfg.bandCounts

    R = results.(sprintf('A_N%d',nBands));

    plot(ax1,D.freqHz/1000,R.linearByFreq, ...
        'LineWidth',1.7, ...
        'DisplayName',sprintf('Top %d',nBands));
end

plot(ax1,D.freqHz/1000,R0.meanLinearByFreq, ...
    'k--','LineWidth',1.5, ...
    'DisplayName','Mean HRTF');

xlabel(ax1,'Frequency (kHz)');
ylabel(ax1,'RMSE (linear magnitude)');
title(ax1,'Linear Magnitude RMSE');
grid(ax1,'on');
legend(ax1,'Location','best');
xlim(ax1,[0 max(D.freqHz)/1000]);

% --- dB magnitude ---
ax2 = nexttile(t);
hold(ax2,'on');

for nBands = cfg.bandCounts

    R = results.(sprintf('A_N%d',nBands));

    plot(ax2,D.freqHz/1000,R.dbByFreq, ...
        'LineWidth',1.7, ...
        'DisplayName',sprintf('Top %d',nBands));
end

plot(ax2,D.freqHz/1000,R0.meanDbByFreq, ...
    'k--','LineWidth',1.5, ...
    'DisplayName','Mean HRTF');

xlabel(ax2,'Frequency (kHz)');
ylabel(ax2,'RMSE (dB)');
title(ax2,'Log-Magnitude RMSE');
grid(ax2,'on');
legend(ax2,'Location','best');
xlim(ax2,[0 max(D.freqHz)/1000]);

sgtitle(t,'Model A | 6-Fold CV | Unseen Subjects');

saveas(fig3, fullfile(cfg.outDir, ...
    'comparison_A_combined.png'));


% ===== PLOT 4: SPATIAL CORRELATION =====

fig4 = figure('Color','w', ...
    'Name','Model A - Spatial Correlation');

hold on;

for nBands = cfg.bandCounts

    R = results.(sprintf('A_N%d',nBands));

    plot(D.freqHz/1000, R.spatialCorrelationByFreq, ...
        'LineWidth',1.7, ...
        'DisplayName',sprintf('Top %d',nBands));
end

xlabel('Frequency (kHz)');
ylabel('Spatial Pearson Correlation');
title('Model A | Spatial Correlation | Unseen Subjects');

legend('Location','best');
grid on;
ylim([-1 1]);
xlim([0 max(D.freqHz)/1000]);

saveas(fig4, fullfile(cfg.outDir, ...
    'comparison_A_spatial_correlation.png'));




%% ===== SECTION 3: VISUALIZE ONE HELD-OUT SUBJECT (A ONLY) =====
subjectIndex=find(D.subjectIDs==cfg.vizSubjectID,1);
assert(~isempty(subjectIndex),'Subject not found.');
assert(ismember(cfg.vizEar,1:2),'Ear must be 1 or 2.');
assert(ismember(cfg.vizNbands,cfg.bandCounts),'Invalid Top N.');
fold=cv.foldID(subjectIndex);
if ~ismember(fold,cfg.foldsToTrain)
    % Helpful when running only fold 1 as a short smoke test.
    fallbackFold=cfg.foldsToTrain(1);
    subjectIndex=cv.testIdx{fallbackFold}(1);
    cfg.vizSubjectID=D.subjectIDs(subjectIndex);
    fold=fallbackFold;
    fprintf('Visualization: selected a trained test subject %d (fold %d).\n', ...
        cfg.vizSubjectID,fold);
end
[~,freqIndex]=min(abs(D.freqHz-cfg.vizFreqHz));
cols=(freqIndex-1)*D.nDirs+(1:D.nDirs);
modelFile=fullfile(cfg.outDir,sprintf('Top%d',cfg.vizNbands), ...
    sprintf('fold_%d.mat',fold));
assert(isfile(modelFile),'Requested subject fold has not been trained.');
S=load(modelFile,'F');F=S.F;
idx=find(F.testIDs==cfg.vizSubjectID,1);
assert(~isempty(idx),'Visualization subject missing from this fold.');
row=idx+(cfg.vizEar-1)*numel(F.testIDs);
original=double(D.Y(subjectIndex+(cfg.vizEar-1)*D.nSubjects,cols)).';
meanMap=double(F.meanLinearByEar(cfg.vizEar,cols)).';
pred=double(F.predictedMagnitude(row,cols)).';
err=abs(pred-original);
errMean=abs(meanMap-original);
tri=convhull(D.dirs);
limits=[min([original;meanMap;pred]),max([original;meanMap;pred])];
if limits(2)<=limits(1), limits(2)=limits(1)+1e-6;end
errLimits=[0,max([err;errMean])];
if errLimits(2)<=0,errLimits(2)=1e-6;end
maps={original,pred,meanMap,err,errMean};
names={'SOFA / SH ground truth','Model A direct prediction', ...
    'Train-ear mean (linear)','|Model A - Truth|','|Mean - Truth|'};
fig=figure('Color','w','Position',[50 50 1400 800], ...
    'Name','Model A: full-band HRTF at one selected frequency');
t=tiledlayout(fig,2,3,'TileSpacing','compact');
for p=1:5
    ax=nexttile(t);
    trisurf(tri,D.dirs(:,1),D.dirs(:,2),D.dirs(:,3),maps{p}, ...
        'Parent',ax,'FaceColor','interp','EdgeColor','none');
    axis(ax,'equal','off');view(ax,35,20);
    if p<=3,clim(ax,limits);else,clim(ax,errLimits);end
    colorbar(ax);title(ax,names{p});
end
ax=nexttile(t);axis(ax,'off');
text(ax,0,0.8,sprintf('A RMSE: %.4f\nMean RMSE: %.4f\nTop %d', ...
    sqrt(mean((pred-original).^2)), ...
    sqrt(mean((meanMap-original).^2)),cfg.vizNbands), ...
    'VerticalAlignment','top','FontSize',12);
colormap(fig,turbo); % Figure handle, NOT tiledlayout handle.
sgtitle(t,sprintf('Model A | Held-out subject %d | ear %d | %.1f Hz', ...
    cfg.vizSubjectID,cfg.vizEar,D.freqHz(freqIndex)));
saveas(fig,fullfile(cfg.outDir,sprintf('example_A_Top%d_subject%d_ear%d.png', ...
    cfg.vizNbands,cfg.vizSubjectID,cfg.vizEar)));



%% ===== SECTION 4: ADDITIONAL EVALUATION =====
% Run Section 0 first. Uses saved predictions.
% Creates only 3 PNG files.

nS = D.nSubjects;
nF = D.nFreq;
nD = D.nDirs;
freq = D.freqHz(:)/1000;

NMSE = nan(nS,nF,2,'single');
baselineNMSE = nan(nS,nF,'single');

% Three test subjects, one ear and one direction
exampleIdx = round(linspace(10,nS-9,3));
[~,dirIdx] = max(D.dirs(:,1));
cols = dirIdx + (0:nF-1)*nD;

gtExamples = nan(3,nF);
predExamples = nan(3,nF);

% 1. LOSS CURVES (TOP 20)

figLoss = figure('Color','w','Visible','off', ...
    'Position',[100 100 1100 650]);
tl = tiledlayout(figLoss,2,3,'TileSpacing','compact');

for b = 1:2

    nBands = cfg.bandCounts(b);

    for fold = 1:cfg.nFolds

        file = fullfile(cfg.outDir, ...
            sprintf('Top%d',nBands), ...
            sprintf('fold_%d.mat',fold));

        S = load(file,'F');
        F = S.F;

        te = cv.testIdx{fold};
        nt = numel(te);

        assert(isequal(F.testIDs(:),D.subjectIDs(te)), ...
            'Test subject mismatch.');

        if nBands == 20
            h = F.trainingHistory;

            ax = nexttile(tl,fold);
            plot(ax,h.epochs,h.trainLoss*F.dbScale^2, ...
                'b','LineWidth',1.4);
            hold(ax,'on');
            plot(ax,h.epochs,h.valLoss*F.dbScale^2, ...
                'r','LineWidth',1.4);

            title(ax,sprintf('Fold %d',fold));
            xlabel(ax,'Epoch');
            ylabel(ax,'MSE (dB^2)');
            grid(ax,'on');

            if fold == 1
                legend(ax,'Train','Validation');
            end
        end

        % 2. NMSE FOR ALL TEST SUBJECTS

        if b == 1
            base = reshape(double(F.meanLinearByEar), ...
                2,nD,nF);
        end

        for j = 1:nt

            s = te(j);

            gt = reshape(double( ...
                D.Y([s,s+nS],:)),2,nD,nF);

            pred = reshape(double( ...
                F.predictedMagnitude([j,j+nt],:)), ...
                2,nD,nF);

            energy = squeeze(sum(sum(gt.^2,1),2));

            err = squeeze(sum(sum((pred-gt).^2,1),2));

            NMSE(s,:,b) = 10*log10(max( ...
                err(:).' ./ max(energy(:).',1e-12),1e-12));

            if b == 1
                errBase = squeeze(sum(sum( ...
                    (base-gt).^2,1),2));

                baselineNMSE(s,:) = 10*log10(max( ...
                    errBase(:).' ./ max(energy(:).',1e-12), ...
                    1e-12));
            end

            % 3. EXAMPLE SPECTRA (TOP 20)

            if nBands == 20
                k = find(exampleIdx == s,1);

                if ~isempty(k)
                    gtExamples(k,:) = double(D.Ydb(s,cols));
                    predExamples(k,:) = ...
                        double(F.predictedDb(j,cols));
                end
            end
        end

        clear S F gt pred base
    end
end

sgtitle(tl,'Model A | Top 20 | Training vs Validation');
saveas(figLoss,fullfile(cfg.outDir,'A_loss.png'));
close(figLoss);


% ===== NMSE MEAN +/- STANDARD DEVIATION =====

assert(all(isfinite(NMSE(:))) && ...
    all(isfinite(baselineNMSE(:))), ...
    'Incomplete test predictions.');

fig = figure('Color','w','Visible','off', ...
    'Position',[100 100 1000 500]);

hold on;
colors = lines(2);

for b = 1:2

    mu = mean(double(NMSE(:,:,b)),1).';
    sd = std(double(NMSE(:,:,b)),0,1).';

    fill([freq;flipud(freq)], ...
        [mu-sd;flipud(mu+sd)],colors(b,:), ...
        'FaceAlpha',0.15,'EdgeColor','none', ...
        'HandleVisibility','off');

    plot(freq,mu,'Color',colors(b,:), ...
        'LineWidth',1.8, ...
        'DisplayName',sprintf('Top %d',cfg.bandCounts(b)));
end

plot(freq,mean(double(baselineNMSE),1), ...
    'k--','LineWidth',1.5, ...
    'DisplayName','Mean HRTF');

xlabel('Frequency (kHz)');
ylabel('NMSE (dB)');
title('Model A | NMSE (mean +/- SD, 96 subjects)');
legend('Location','best');
grid on;
xlim([0 freq(end)]);

saveas(fig,fullfile(cfg.outDir,'A_NMSE.png'));
close(fig);


% ===== GROUND TRUTH VS PREDICTION =====

fig = figure('Color','w','Visible','off', ...
    'Position',[100 100 1000 750]);

tl = tiledlayout(fig,3,1,'TileSpacing','compact');

for k = 1:3

    ax = nexttile(tl);

    plot(ax,freq,gtExamples(k,:), ...
        'k','LineWidth',1.3);
    hold(ax,'on');

    plot(ax,freq,predExamples(k,:), ...
        'r','LineWidth',1.3);

    title(ax,sprintf('Unseen Subject %d | Left Ear', ...
        D.subjectIDs(exampleIdx(k))));

    ylabel(ax,'Magnitude (dB)');
    xlabel(ax,'Frequency (kHz)');
    grid(ax,'on');
    xlim(ax,[0 freq(end)]);

    if k == 1
        legend(ax,'Ground Truth','Prediction');
    end
end

sgtitle(tl,sprintf( ...
    'Model A | Top 20 | Direction %d',dirIdx));

saveas(fig,fullfile(cfg.outDir,'A_GT_vs_Prediction.png'));
close(fig);

clear S F gt pred NMSE baselineNMSE
disp('Section 4 completed.');


%% ===== SECTION 5: FULL-BAND HRTF MAP COMPARISON =====
% Run Section 0 first. No retraining.

subjectID = 10;
ear = 1;        % 1 = Left, 2 = Right
nBands = 20;

s = find(D.subjectIDs == subjectID,1);
assert(~isempty(s),'Subject not found.');

fold = cv.foldID(s);

file = fullfile(cfg.outDir, ...
    sprintf('Top%d',nBands),sprintf('fold_%d.mat',fold));

S = load(file,'F');
F = S.F;

j = find(F.testIDs == subjectID,1);
assert(~isempty(j),'Subject not found in test predictions.');

% Extract all 64 directions and 2049 frequency bins
gtRow = s + (ear-1)*D.nSubjects;
predRow = j + (ear-1)*numel(F.testIDs);

GT = reshape(double(D.Ydb(gtRow,:)),D.nDirs,D.nFreq);
Pred = reshape(double(F.predictedDb(predRow,:)),D.nDirs,D.nFreq);

freq = D.freqHz(:)/1000;

% Shared color scale
limits = [min([GT(:);Pred(:)]),max([GT(:);Pred(:)])];

fig = figure('Color','w','Position',[100 100 1200 450]);
t = tiledlayout(fig,1,2,'TileSpacing','compact');

ax1 = nexttile(t);
imagesc(ax1,freq,1:D.nDirs,GT);
axis(ax1,'xy');
clim(ax1,limits);
colorbar(ax1);
title(ax1,'Ground Truth');
xlabel(ax1,'Frequency (kHz)');
ylabel(ax1,'Direction Index');

ax2 = nexttile(t);
imagesc(ax2,freq,1:D.nDirs,Pred);
axis(ax2,'xy');
clim(ax2,limits);
colorbar(ax2);
title(ax2,'Prediction');
xlabel(ax2,'Frequency (kHz)');
ylabel(ax2,'Direction Index');

colormap(fig,turbo);

sgtitle(t,sprintf('Model A | Subject %d | Ear %d | Top %d', ...
    subjectID,ear,nBands));

saveas(fig,fullfile(cfg.outDir,'A_fullband_map.png'));


%% ===== LOCAL FUNCTIONS (MODEL A ONLY) =====
function out=iIf(test,a,b)
if test,out=a;else,out=b;end
end

function layers=iBuildMLP(nInputs,nOutput,cfg)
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
end

function iSmokeCheckMLP(net,nInputs,D,useGPU)
x=zeros(nInputs,2,'single');
if useGPU,x=gpuArray(x);end
Y=predict(net,dlarray(x,'CB'));
assert(isequal(size(Y),[D.nOutput,2]),'MLP output must be 131136 x batch.');
assert(all(isfinite(gather(extractdata(Y))),'all'), ...
    'MLP initialization produced NaN/Inf.');
end

function [bestNet,history]=iTrainA(net,Xtr,Ttr,Xva,Tva,cfg,useGPU)
nTrain=size(Xtr,1);
trLoss=zeros(cfg.maxEpochs,1);
valLoss=zeros(cfg.maxEpochs,1);
avgGrad=[];avgSqGrad=[];iteration=0;
bestLoss=inf;bestEpoch=0;bestNet=net;badEpochs=0;
for epoch=1:cfg.maxEpochs
    shuffled=randperm(nTrain);
    weightedLoss=0;
    for st=1:cfg.batchSize:nTrain
        idx=shuffled(st:min(st+cfg.batchSize-1,nTrain));
        x=single(Xtr(idx,:).');
        target=single(Ttr(idx,:).');
        if useGPU,x=gpuArray(x);target=gpuArray(target);end
        dlX=dlarray(x,'CB');dlT=dlarray(target,'CB');
        [gradients,lossValue]=dlfeval(@iGradientsA,net,dlX,dlT,cfg.l2);
        iteration=iteration+1;
        [net,avgGrad,avgSqGrad]=adamupdate(net,gradients,avgGrad,avgSqGrad, ...
            iteration,cfg.learnRate);
        weightedLoss=weightedLoss+numel(idx)*double(gather(extractdata(lossValue)));
    end
    trLoss(epoch)=weightedLoss/nTrain;
    valLoss(epoch)=iValidationA(net,Xva,Tva,cfg,useGPU);
    assert(isfinite(valLoss(epoch)),'Nonfinite validation loss.');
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
    if badEpochs>=cfg.validationPatience,break;end
end
history.epochs=(1:epoch).';
history.trainLoss=trLoss(1:epoch);
history.valLoss=valLoss(1:epoch);
history.bestEpoch=bestEpoch;
history.bestVal=bestLoss;
end

function [gradients,lossDb]=iGradientsA(net,dlX,dlT,l2)
Y=forward(net,dlX);
lossDb=mean((Y-dlT).^2,'all');
regularization=0;
for p=1:height(net.Learnables)
    if strcmp(char(net.Learnables.Parameter(p)),'Weights')
        w=net.Learnables.Value{p};
        regularization=regularization+sum(w.^2,'all');
    end
end
gradients=dlgradient(lossDb+l2*regularization,net.Learnables);
end

function loss=iValidationA(net,X,T,cfg,useGPU)
weightedLoss=0;
n=size(X,1);
for st=1:cfg.validationBatchSize:n
    idx=st:min(st+cfg.validationBatchSize-1,n);
    x=single(X(idx,:).');target=single(T(idx,:).');
    if useGPU,x=gpuArray(x);target=gpuArray(target);end
    Y=predict(net,dlarray(x,'CB'));
    E=Y-dlarray(target,'CB');
    batchLoss=mean(E.^2,'all');
    weightedLoss=weightedLoss+numel(idx)*double(gather(extractdata(batchLoss)));
end
loss=weightedLoss/n;
end

function flat=iPredictMLP(net,X,batchSize,D,useGPU)
n=size(X,1);
flat=zeros(n,D.nOutput,'single');
for st=1:batchSize:n
    idx=st:min(st+batchSize-1,n);
    x=single(X(idx,:).');
    if useGPU,x=gpuArray(x);end
    Y=single(gather(extractdata(predict(net,dlarray(x,'CB')))));
    assert(isequal(size(Y),[D.nOutput,numel(idx)]),'Bad MLP output shape.');
    flat(idx,:)=Y.';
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



function iPlotComparisonA(results,D,cfg)
for metricIndex=1:3
    switch metricIndex
        case 1
            field='dbByFreq';meanField='meanDbByFreq';
            yName='RMSE (dB magnitude)';fName='comparison_A_dB.png';
        case 2
            field='linearByFreq';meanField='meanLinearByFreq';
            yName='RMSE (linear magnitude)';fName='comparison_A_linear.png';
        otherwise
            field='spatialCorrelationByFreq';meanField='';
            yName='Spatial Pearson r';fName='comparison_A_spatial_correlation.png';
    end
    f=figure('Color','w','Name',yName);
    ax=axes(f);hold(ax,'on');
    for nBands=cfg.bandCounts
        key=sprintf('A_N%d',nBands);
        plot(ax,D.freqHz,results.(key).(field),'LineWidth',1.5, ...
            'DisplayName',sprintf('Model A / Top %d',nBands));
    end
    if metricIndex~=3
        first=sprintf('A_N%d',cfg.bandCounts(1));
        plot(ax,D.freqHz,results.(first).(meanField), ...
            'k--','LineWidth',1.5,'DisplayName','Train-ear mean baseline');
    else
        ylim(ax,[-1 1]);
    end
    xlabel(ax,'Frequency (Hz)');ylabel(ax,yName);
    title(ax,'Model A | Unseen subjects | subject-disjoint CV');
    legend(ax,'Location','best');grid(ax,'on');
    xlim(ax,[D.freqHz(1),D.freqHz(end)]);
    saveas(f,fullfile(cfg.outDir,fName));
end
end
