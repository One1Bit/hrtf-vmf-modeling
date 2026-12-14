%% vMF Set Encoder | Steps 3.1-3.3 + Step 4 | Linear PCA NMSE v6
% Single-ear band processing; no binaural fusion.
% Version: v6, train/evaluate linear-magnitude NMSE with a weighted LINEAR PCA basis.
% Requires MATLAB + Deep Learning Toolbox and the existing K=10 .mat file.
% Steps 3.1-3.3: architecture/permutation tests before training.
% Step 4: optimize linear-magnitude NMSE with a FIXED linear-NMSE PCA decoder.
% After training: repeat 3A on predictions, run 3B and 3C.
% One ear at a time; no binaural fusion or phase prediction.

clear; clc;
fprintf('vMF Set Encoder v6 | weighted linear-PCA NMSE experiment\n');

%% 0 | SETTINGS — only edit this section
cfg.rootDir      = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.vmfFile      = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=10_full.mat');

% SELECT EXPERIMENT:
% 'sanity' = memorize a few training subjects using fixed frequency picks.
%            No validation/test tuning or conclusions about generalization.
% 'normal' = train on all PCA training subjects; validation + independent test.
cfg.runMode      = 'normal';      % 'normal' / 'sanity'
cfg.ears         = 1;             % 1=left, 2=right; trained independently
cfg.foldsToTrain = 1;             % first verify one fold; 1:6 later
cfg.rank         = 64;            % 32 or 64; must match saved magnitude PCA
cfg.M            = 64;            % 64 observed bins out of 2048 positive vMF bins
cfg.K            = 10;
cfg.seed         = 42;

% FREQUENCY DESIGN (NORMAL MODE):
% 'fixed_shared': choose ONE random set of M frequencies, once. It remains
%                 identical for EVERY train/validation/test subject, for
%                 EVERY minibatch and EVERY epoch. Same set across folds/ears.
% 'random_per_subject': previous behavior; redraw M bands for each subject
%                       on every training minibatch, with random val/test hints.
cfg.frequencyMode = 'fixed_shared';
cfg.frequencySeed = 2026;       % independent from network initialization
cfg.reportTrainLatentMSE = true; % optional latent diagnostic in fixed-shared mode

% Main experiment: per-subject NMSE on LINEAR HRTF MAGNITUDE.
% 'linear_nmse': optimize EXACTLY the part of full-band per-subject NMSE
%                affected by predicted PCA coefficients (weighted latent loss).
%                Orthogonal PCA residual is constant, so no full B*Z in backprop.
% 'latent_mse': old, unweighted latent objective; validation still uses NMSE.
% PCA decoder is rebuilt on LINEAR magnitudes with weighted training PCA.
cfg.lossMode = 'linear_nmse';

% SANITY MODE — 4 subjects, same M frequency bins every epoch.
cfg.sanityNSubjects  = 4;
cfg.sanityEpochs     = 300;
cfg.sanityBatchSize  = 4;
cfg.sanityLogEvery   = 10;
cfg.sanityPassLoss   = 0.02;    % diagnostic target, not an assertion

% NORMAL MODE — all training subjects, frequency policy above.
cfg.normalEpochs     = 200;
cfg.normalBatchSize  = 8;
cfg.normalPatience   = 30;
cfg.minDeltaNmse     = 1e-5; % minimum improvement in dimensionless NMSE
cfg.valRepeats       = 2;
cfg.testRepeats      = 3;

% Common trainable-network hyperparameters.
cfg.learningRate  = 1e-3;
cfg.psiWidth      = 32;
cfg.psiDim        = 24;
cfg.phiWidth      = 32;
cfg.embedDim      = 32;
cfg.bandHidden    = 64;
cfg.bandDim       = 48;
cfg.headHidden    = 64;

% Diagnostics (3.1-3.3, then 3A/3B/3C after NORMAL training).
cfg.subjectCount  = 3;         % diagnostics only; NOT training size
cfg.bandCount     = 12;        % diagnostics only
cfg.permutations  = 20;
cfg.tolerance     = 2e-5;
cfg.postBandTolerance = 5e-5;
cfg.postPredTolerance = 1e-4;
cfg.plot3C       = true;     % optionally one figure in normal mode
cfg.dbFloor       = 1e-4;      % must match LINEAR-magnitude PCA basis
cfg.overwriteModel = true;     % separate sanity/normal filenames; reruns allowed

% Derived settings; these should not require editing.
assert(any(strcmp(cfg.runMode,{'sanity','normal'})), ...
    'cfg.runMode must be sanity or normal.');
assert(any(strcmp(cfg.frequencyMode,{'fixed_shared','random_per_subject'})), ...
    'cfg.frequencyMode must be fixed_shared or random_per_subject.');
assert(any(strcmp(cfg.lossMode,{'linear_nmse','latent_mse'})), ...
    'cfg.lossMode must be linear_nmse or latent_mse.');
isSanity = strcmp(cfg.runMode,'sanity');
isFixedShared = strcmp(cfg.frequencyMode,'fixed_shared');
if isSanity
    cfg.maxEpochs = cfg.sanityEpochs;
    cfg.batchSize = cfg.sanityBatchSize;
else
    cfg.maxEpochs = cfg.normalEpochs;
    cfg.batchSize = cfg.normalBatchSize;
end
cfg.pcaDir = fullfile(cfg.rootDir,'results', ...
    sprintf('magnitude_linear_nmse_pca_basis_R%d',cfg.rank));
cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
assert(cfg.sanityNSubjects>=1 && cfg.M>=1 && cfg.batchSize>=1 && ...
    cfg.maxEpochs>=1 && cfg.learningRate>0 && cfg.normalPatience>=1 && ...
    cfg.valRepeats>=1 && cfg.testRepeats>=1);

%% 3.1 | Load K=10 vMF fits and prepare component features
rng(cfg.seed,'twister');
assert(isfile(cfg.vmfFile), 'Missing file: %s', cfg.vmfFile);
D = load(cfg.vmfFile,'allModels','subjectIDs','frequencies');
assert(isfield(D,'allModels') && isfield(D,'subjectIDs') && ...
       isfield(D,'frequencies'), 'K=10 MAT file has missing fields.');

[nSubjects,nFreq,nEars] = size(D.allModels);
assert(numel(D.subjectIDs)==nSubjects && numel(D.frequencies)==nFreq, ...
    'Subject/frequency metadata is inconsistent with allModels.');
assert(all(ismember(cfg.ears,1:nEars)), 'Requested ear not available.');

subjectIdx = unique(round(linspace(1,nSubjects,min(cfg.subjectCount,nSubjects))));
freqIdx    = unique(round(linspace(1,nFreq,min(cfg.bandCount,nFreq))));

% X: 5 x K x B, where B = selected subject-ear-frequency observations.
% Features per component: [pi; mu_x; mu_y; mu_z; log1p(kappa)].
% The global scale is stored separately in meta.logScale for Step 4.1.
[X,meta] = collectBands(D,subjectIdx,freqIdx,cfg.ears,cfg.K);
B = size(X,3);
fprintf('3.1 OK: %d subjects, %d frequencies, %d ear(s), %d bands.\n', ...
    numel(subjectIdx),numel(freqIdx),numel(cfg.ears),B);
fprintf('         X shape = [%d x %d x %d];  scale/frequency in meta.\n',size(X));

%% 3.2 | Shared pairwise psi, component update phi, symmetric pooling
% psi receives 11 numbers: [v_k(5); v_j(5); dot(mu_k,mu_j)(1)].
% phi receives [v_k(5); sum_j psi(...)(psiDim)].
% Both are shared MLPs with differentiable dlarray parameters.
% They are RANDOMLY INITIALIZED here; learning happens later in Step 4.1.
encoder.psi = initMLP(11,cfg.psiWidth,cfg.psiDim);
encoder.phi = initMLP(5+cfg.psiDim,cfg.phiWidth,cfg.embedDim);

[bandEmbedding,componentEmbedding] = encodeVMFBands(X,encoder);
refBand = extractdata(bandEmbedding);           % embedDim x B
refComp = extractdata(componentEmbedding);      % embedDim x K x B
fprintf('3.2 OK: component embeddings [%d x %d x %d]; band embeddings [%d x %d].\n', ...
    size(refComp,1),size(refComp,2),size(refComp,3), ...
    size(refBand,1),size(refBand,2));

%% 3.3 | Test component equivariance and band permutation invariance (3A)
% Shuffle component order INDEPENDENTLY within each band.
% After shuffling: individual component embeddings must permute in the
% same way (equivariance), while pooled band embeddings must stay equal.
maxInvariantError = 0;
maxEquivariantError = 0;
for trial = 1:cfg.permutations
    Xperm = X;
    perm = zeros(cfg.K,B);
    for b = 1:B
        perm(:,b) = randperm(cfg.K).';
        Xperm(:,:,b) = X(:,perm(:,b),b);
    end

    [bandP,compP] = encodeVMFBands(Xperm,encoder);
    bandP = extractdata(bandP);
    compP = extractdata(compP);
    maxInvariantError = max(maxInvariantError, ...
        max(abs(bandP(:)-refBand(:))));
    for b = 1:B
        expected = refComp(:,perm(:,b),b);
        actual   = compP(:,:,b);
        maxEquivariantError = max(maxEquivariantError, ...
            max(abs(actual(:)-expected(:))));
    end
end

fprintf('3.3 | max band-invariance error:    %.3e\n',maxInvariantError);
fprintf('    | max component-equivariance error: %.3e\n',maxEquivariantError);
assert(maxInvariantError < cfg.tolerance && ...
       maxEquivariantError < cfg.tolerance, ...
       'Permutation test FAILED. Check feature ordering and pooling.');
fprintf('3A PASS: permutation invariance / equivariance within tolerance %.1e.\n', ...
    cfg.tolerance);

%% 4.1 | Train sparse vMF encoder; fixed LINEAR-NMSE PCA decoder
% Never fit a PCA basis here; the saved training-only PCA basis stays fixed.
% Both modes use the exact original PCA subject split.
% Guard against using MATLAB's 'Run Section' on Step 4 alone.
if ~exist('cfg','var') || ~exist('D','var') || ...
        ~exist('isSanity','var') || ~exist('encoder','var') || ...
        ~exist('subjectIdx','var')
    error(['Step 4 requires initialization in sections 0 and 3.1-3.3. ', ...
        'Run the ENTIRE script with Run (F5), not Run Section.']);
end
assert(isfield(D,'allModels') && isfield(D,'frequencies'), ...
    'vMF data not initialized. Run the full script.');
% Derive frequency count directly from the loaded vMF data at Step 4.
% This prevents a stale/missing standalone nFreq variable.
nFreq = size(D.allModels,2);
assert(nFreq == numel(D.frequencies), 'vMF frequency count mismatch.');
assert(isfolder(cfg.pcaDir),'PCA basis folder not found: %s',cfg.pcaDir);
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0 && ...
       exist('fibonacci_sphere','file')~=0, ...
       'Add SOFAload, real_sh_matrix, fibonacci_sphere to MATLAB path.');
assert(cfg.M<=nFreq && all(ismember(cfg.foldsToTrain,1:6)));

[dirs64,az64,el64] = fibonacci_sphere(64);
Y64 = real_sh_matrix(16,az64,el64);
fprintf('\n4.1 | MODE=%s | frequencyMode=%s | PCA rank=%d | observed bands M=%d\n', ...
    cfg.runMode,cfg.frequencyMode,cfg.rank,cfg.M);

for ear = cfg.ears
    for fold = cfg.foldsToTrain
        pcaFile = fullfile(cfg.pcaDir,sprintf('fold_%d_ear_%d.mat',fold,ear));
        % Different filename protects the earlier normal/random experiment.
        if isSanity
            modelTag='sanity_linearPCA_v6';
        else
            modelTag=['normal_' cfg.frequencyMode '_' cfg.lossMode '_linearPCA_v6'];
        end
        modelFile = fullfile(cfg.pcaDir, ...
            sprintf('vmf_encoder_%s_fold_%d_ear_%d.mat',modelTag,fold,ear));
        assert(isfile(pcaFile),'Missing PCA file: %s',pcaFile);
        assert(~isfile(modelFile) || cfg.overwriteModel, ...
            'Model already exists: %s. Set cfg.overwriteModel=true to replace.',modelFile);
        T = load(pcaFile,'basis','meanVec','trainLatent','meta','magnitudeMetrics');
        pm = T.meta;
        assert(strcmp(pm.targetMode,'magnitude_linear_nmse') && ...
               pm.latentDim==cfg.rank && pm.ear==ear && ...
               pm.fold==fold && pm.nDirs==64 && pm.Nfft==4096 && ...
               pm.L==16 && abs(pm.dbFloor-cfg.dbFloor)<1e-12, ...
               'PCA basis is not the linear-magnitude NMSE version; run new Step 2 first.');
        assert(isequal(double(pm.subjectIDs(:)),double(D.subjectIDs(:))), ...
            'Subject order mismatch between PCA and vMF.');
        assert(max(abs(double(pm.dirs64(:))-double(dirs64(:))))<1e-10, ...
            'PCA direction grid mismatch.');
        assert(isequal(size(T.basis),[64*2049,cfg.rank]) && ...
               numel(T.meanVec)==64*2049, 'Invalid PCA output dimensions.');
        tr=pm.trainIdx(:); va=pm.valIdx(:); te=pm.testIdx(:);
        assert(numel(tr)==70 && numel(va)==10 && numel(te)==16 && ...
               isempty(intersect(tr,va)) && isempty(intersect(tr,te)) && ...
               isempty(intersect(va,te)), 'Invalid train/val/test split.');
        assert(isequal(size(T.trainLatent),[cfg.rank,numel(tr)]));

        % Select SUBJECT POSITIONS within the PCA training set. These
        % positions index BOTH tr and the matching trainLatent columns.
        if isSanity
            usedPositions=(1:cfg.sanityNSubjects).';
        else
            usedPositions=(1:numel(tr)).';
        end
        assert(~isSanity || cfg.sanityNSubjects<=numel(tr), ...
            'sanityNSubjects exceeds the PCA training subject count.');
        trainSubjects=tr(usedPositions);
        nTrain=numel(trainSubjects);
        assert(nTrain==numel(usedPositions) && nTrain<=numel(tr) && ...
            isequal(size(T.trainLatent(:,usedPositions)),[cfg.rank,nTrain]), ...
            'Training subset / PCA latent columns mismatch.');
        fprintf('\n  Ear %d fold %d | mode=%s | training subjects=%d / %d\n', ...
            ear,fold,cfg.runMode,nTrain,numel(tr));

        rng(cfg.seed+1000*ear+fold,'twister');
        params.encoder.psi=initMLP(11,cfg.psiWidth,cfg.psiDim);
        params.encoder.phi=initMLP(5+cfg.psiDim,cfg.phiWidth,cfg.embedDim);
        params.band=initMLP(cfg.embedDim+3,cfg.bandHidden,cfg.bandDim);
        params.head=initMLP(cfg.bandDim,cfg.headHidden,cfg.rank);
        params.head.W2=dlarray(0.01*extractdata(params.head.W2));

        % Training-only global scaling; do NOT separately whiten each PC.
        latentScale=single(sqrt(mean(double(T.trainLatent(:)).^2)));
        assert(isfinite(latentScale) && latentScale>0);
        zTrainNorm=single(T.trainLatent(:,usedPositions)/latentScale);

        % A single shared frequency set is created with a dedicated seed.
        % It is identical across subjects, batches, epochs, folds and ears.
        sharedFreqIdx=[];
        if isSanity
            fixedTrainPicks=drawFrequencyPicks(nFreq,cfg.M,nTrain,1);
            valPicks=[]; testPicks=[]; valTarget=[]; testTarget=[];
            fprintf('  SANITY: %d fixed bands per subject, no validation/early stopping.\n',cfg.M);
        else
            if isFixedShared
                sharedFreqIdx=drawFixedSharedFrequencySet(nFreq,cfg.M,cfg.frequencySeed);
                fixedTrainPicks=repmat(sharedFreqIdx,1,nTrain);
                valPicks=repmat(sharedFreqIdx,1,numel(va));
                testPicks=repmat(sharedFreqIdx,1,numel(te));
                assert(isequal(fixedTrainPicks(:,1),valPicks(:,end)) && ...
                       isequal(fixedTrainPicks(:,end),testPicks(:,1)), ...
                       'Shared frequency indices are not identical.');
                fprintf('  FIXED SHARED: %d identical bins for all %d train, %d val, %d test subjects.\n', ...
                    cfg.M,nTrain,numel(va),numel(te));
                fprintf('  Shared bands: seed=%d | first Hz=%.1f | last Hz=%.1f | %d unique bins.\n', ...
                    cfg.frequencySeed,double(D.frequencies(sharedFreqIdx(1))), ...
                    double(D.frequencies(sharedFreqIdx(end))),numel(unique(sharedFreqIdx)));
            else
                fixedTrainPicks=[];
                valPicks=drawFrequencyPicks(nFreq,cfg.M,numel(va),cfg.valRepeats);
                testPicks=drawFrequencyPicks(nFreq,cfg.M,numel(te),cfg.testRepeats);
                fprintf('  RANDOM PER SUBJECT: fresh training bands each minibatch.\n');
            end
            fprintf('  Loading %d validation and %d test SOFA targets...\n', ...
                numel(va),numel(te));
            % Targets are LINEAR HRTF magnitudes, as in Step 2.
            trainTarget=loadMagnitudeTargets(cfg.dataDir,D.subjectIDs, ...
                trainSubjects,ear,4096,16,Y64,cfg.dbFloor);
            trainAmplitude=trainTarget;
            % Weighted train-only mean from the rebuilt PCA (also minimizes
            % mean per-subject NMSE among constant reconstructions).
            linearMean=T.meanVec;
            valTarget=loadMagnitudeTargets(cfg.dataDir,D.subjectIDs,va,ear, ...
                4096,16,Y64,cfg.dbFloor);
            testTarget=loadMagnitudeTargets(cfg.dataDir,D.subjectIDs,te,ear, ...
                4096,16,Y64,cfg.dbFloor);
            % Orthonormal PCA projection is the minimum-NMSE reconstruction
            % achievable by the fixed linear subspace for each subject.
            oracle=pcaOracleStats(testTarget,T.meanVec,T.basis,linearMean,cfg.dbFloor);
            if isfield(T,'magnitudeMetrics') && isfield(T.magnitudeMetrics,'nmse')
                assert(abs(oracle.nmse-T.magnitudeMetrics.nmse)<1e-3, ...
                    'SOFA target transform does not match saved PCA NMSE.');
            end
            fprintf('  Linear PCA oracle NMSE %.5f | weighted-mean baseline NMSE %.5f\n', ...
                oracle.nmse,oracle.baselineNmse);
            fprintf('  Secondary dB RMSE: PCA %.3f | mean baseline %.3f dB\n', ...
                oracle.rmseDb,oracle.baselineRmseDb);
        end

        avgGrad=[]; avgSqGrad=[]; iter=0;
        bestScore=Inf; bestEpoch=0; patienceCounter=0;
        history.trainLoss=zeros(cfg.maxEpochs,1);
        history.valDb=nan(cfg.maxEpochs,1);
        history.valNmse=nan(cfg.maxEpochs,1);
        for epoch=1:cfg.maxEpochs
            order=randperm(nTrain);
            assert(numel(order)==nTrain,'Training order mismatch.');
            sumLoss=0; samplesSeen=0;
            for first=1:cfg.batchSize:nTrain
                % IMPORTANT: index the minibatch relative to nTrain,
                % NOT 70 PCA-training subjects (fixes the former crash).
                loc=order(first:min(first+cfg.batchSize-1,nTrain));
                assert(all(loc>=1 & loc<=nTrain),'Minibatch index outside active training subset.');
                batchSubjects=trainSubjects(loc);
                if isSanity || isFixedShared
                    freqPick=fixedTrainPicks(:,loc,1);
                else
                    newPicks=drawFrequencyPicks(nFreq,cfg.M,numel(loc),1);
                    freqPick=newPicks(:,:,1);
                end
                [batchX,batchAux]=collectSparseBatch(D,batchSubjects,ear, ...
                    freqPick,cfg.K);
                if isSanity
                    % Memorization sanity check: fit four linear-PCA score vectors.
                    [loss,grads]=dlfeval(@modelGradients,params, ...
                        batchX,batchAux,cfg.M,zTrainNorm(:,loc),[], ...
                        T.meanVec,T.basis,latentScale,'latent_mse');
                else
                    [loss,grads]=dlfeval(@modelGradients,params, ...
                        batchX,batchAux,cfg.M,zTrainNorm(:,loc), ...
                        trainAmplitude(:,loc),T.meanVec,T.basis, ...
                        latentScale,cfg.lossMode);
                end
                iter=iter+1;
                [params,avgGrad,avgSqGrad]=adamupdate(params,grads, ...
                    avgGrad,avgSqGrad,iter,cfg.learningRate);
                lossValue=double(extractdata(loss));
                assert(isfinite(lossValue),'Nonfinite training loss.');
                sumLoss=sumLoss+lossValue*numel(loc);
                samplesSeen=samplesSeen+numel(loc);
            end
            history.trainLoss(epoch)=sumLoss/samplesSeen;
            if isSanity
                score=history.trainLoss(epoch);
                if epoch==1 || mod(epoch,cfg.sanityLogEvery)==0 || ...
                        epoch==cfg.maxEpochs
                    fprintf('    Epoch %03d | fixed-hint train latent loss %.6f\n', ...
                        epoch,history.trainLoss(epoch));
                end
            else
                valStats=evaluateSparseReconstruction(D,va,ear,valPicks,params, ...
                    cfg.K,cfg.M,latentScale,T.meanVec,T.basis,valTarget,cfg.dbFloor);
                history.valDb(epoch)=valStats.rmseDb;
                history.valNmse(epoch)=valStats.nmse;
                score=valStats.nmse;
                fprintf('    Epoch %03d | %s excess-NMSE loss %.5f | val NMSE %.5f (%.2f%%) | val RMSE %.3f dB\n', ...
                    epoch,cfg.lossMode,history.trainLoss(epoch), ...
                    valStats.nmse,100*valStats.nmse,valStats.rmseDb);
            end
            % In normal mode use validation; in sanity mode use train loss.
            if score<bestScore-(~isSanity)*cfg.minDeltaNmse
                bestScore=score; bestEpoch=epoch; bestParams=params;
                patienceCounter=0;
            elseif ~isSanity
                patienceCounter=patienceCounter+1;
                if patienceCounter>=cfg.normalPatience
                    fprintf('    Early stopping: %d epochs without validation improvement.\n', ...
                        cfg.normalPatience);
                    break
                end
            end
        end
        history.trainLoss=history.trainLoss(1:epoch);
        history.valDb=history.valDb(1:epoch);
        history.valNmse=history.valNmse(1:epoch);
        params=bestParams;
        fprintf('  Best epoch %d | %s score %.6f\n',bestEpoch, ...
            cfg.runMode,bestScore);

        if isSanity
            % Evaluate the memorized examples using SAME observed bands.
            trainTarget=loadMagnitudeTargets(cfg.dataDir,D.subjectIDs, ...
                trainSubjects,ear,4096,16,Y64,cfg.dbFloor);
            trainPCA=pcaOracleStats(trainTarget,T.meanVec,T.basis,[],cfg.dbFloor);
            trainRecon=evaluateSparseReconstruction(D,trainSubjects,ear, ...
                fixedTrainPicks,params,cfg.K,cfg.M,latentScale, ...
                T.meanVec,T.basis,trainTarget,cfg.dbFloor);
            [sanityX,sanityAux]=collectSparseBatch(D,trainSubjects,ear, ...
                fixedTrainPicks(:,:,1),cfg.K);
            zPred=double(extractdata(forwardSparse(sanityX,sanityAux,params,cfg.M)));
            trainLossFinal=mean((zPred(:)-double(zTrainNorm(:))).^2);
            fprintf('  SANITY FINAL | latent MSE %.6g | encoder NMSE %.5f | PCA projection NMSE %.5f\n', ...
                trainLossFinal,trainRecon.nmse,trainPCA.nmse);
            fprintf('  SANITY dB RMSE | encoder %.3f | PCA projection %.3f\n', ...
                trainRecon.rmseDb,trainPCA.rmseDb);
            if trainLossFinal<cfg.sanityPassLoss
                fprintf('  SANITY: memorization criterion met (loss < %.4f).\n',cfg.sanityPassLoss);
            else
                fprintf('  SANITY: memorization criterion NOT met (loss >= %.4f).\n',cfg.sanityPassLoss);
            end
            testStats=[]; similarity=[]; embedding2D=[];
            post3A=testLearnedPermutation(params, ...
                sanityX(:,:,1:cfg.M),sanityAux(:,1:cfg.M),cfg.M, ...
                cfg.permutations,latentScale,T.basis);
            fprintf('  3A trained | band error %.3g | latent error %.3g\n', ...
                post3A.maxBandError,post3A.maxPredictionError);
            if ~(post3A.maxComponentEquivarianceError<cfg.postBandTolerance && ...
                    post3A.maxBandError<cfg.postBandTolerance && ...
                    post3A.maxPredictionError<cfg.postPredTolerance)
                warning('Trained permutation errors exceeded tolerance; see post3A in saved model.');
            end
            fprintf('  3B/3C skipped in SANITY mode (not a generalization experiment).\n');
        else
            %% 4.2 | Independent test, fixed bands, no model tuning
            trainLatentMSE=NaN;
            if cfg.reportTrainLatentMSE && isFixedShared
                trainPred=zeros(cfg.rank,nTrain,'single');
                for firstTrain=1:cfg.batchSize:nTrain
                    locTrain=firstTrain:min(firstTrain+cfg.batchSize-1,nTrain);
                    [xTrain,auxTrain]=collectSparseBatch(D,trainSubjects(locTrain),ear, ...
                        fixedTrainPicks(:,locTrain),cfg.K);
                    trainPred(:,locTrain)=single(extractdata( ...
                        forwardSparse(xTrain,auxTrain,params,cfg.M)));
                end
                deltaTrain=double(trainPred)-double(zTrainNorm);
                trainLatentMSE=mean(deltaTrain(:).^2);
                fprintf('  TRAIN | final fixed-hint normalized latent MSE %.6f\n',trainLatentMSE);
                clear xTrain auxTrain trainPred deltaTrain
            end
            testStats=evaluateSparseReconstruction(D,te,ear,testPicks,params, ...
                cfg.K,cfg.M,latentScale,T.meanVec,T.basis,testTarget,cfg.dbFloor);
            testStats.pcaProjectionNmse=oracle.nmse;
            testStats.meanBaselineNmse=oracle.baselineNmse;
            testStats.pcaProjectionDb=oracle.rmseDb;
            testStats.meanDbBaselineDb=oracle.baselineRmseDb;
            testStats.fold=fold; testStats.ear=ear;
            fprintf('  TEST NMSE | weighted mean %.5f | linear PCA oracle %.5f | encoder %.5f\n', ...
                testStats.meanBaselineNmse,testStats.pcaProjectionNmse,testStats.nmse);
            fprintf('  TEST dB RMSE | weighted mean %.3f | PCA projection %.3f | encoder %.3f dB\n', ...
                testStats.meanDbBaselineDb,testStats.pcaProjectionDb,testStats.rmseDb);
            if isFixedShared
                trainPicksForMetrics=fixedTrainPicks;
                trainStats=evaluateSparseReconstruction(D,trainSubjects,ear, ...
                    trainPicksForMetrics,params,cfg.K,cfg.M,latentScale, ...
                    T.meanVec,T.basis,trainTarget,cfg.dbFloor);
                fprintf('  TRAIN | encoder NMSE %.5f (%.2f%%) | RMSE %.3f dB\n', ...
                    trainStats.nmse,100*trainStats.nmse,trainStats.rmseDb);
            else
                trainStats=[];
            end

            %% 3A | Post-training component + observed-band permutations
            [xPerm,auxPerm]=collectSparseBatch(D,te(1),ear, ...
                testPicks(:,1,1),cfg.K);
            post3A=testLearnedPermutation(params,xPerm,auxPerm,cfg.M, ...
                cfg.permutations,latentScale,T.basis);
            fprintf('  3A trained | equivariance %.3g | band invariance %.3g | normalized latent %.3g | reconstructed linear %.3g\n', ...
                post3A.maxComponentEquivarianceError,post3A.maxBandError, ...
                post3A.maxPredictionError,post3A.maxReconstructionLinearError);
            if ~(post3A.maxComponentEquivarianceError<cfg.postBandTolerance && ...
                    post3A.maxBandError<cfg.postBandTolerance && ...
                    post3A.maxPredictionError<cfg.postPredTolerance)
                warning('Trained 3A permutation errors exceeded tolerance; see post3A in saved model.');
            end

            %% 3B | Learned band embedding vs exact spherical vMF similarity
            diagSubjects=te(unique(round(linspace(1,numel(te), ...
                min(cfg.subjectCount,numel(te))))));
            diagFreqs=unique(round(linspace(1,nFreq,min(cfg.bandCount,nFreq))));
            [diagX,diagMeta]=collectBands(D,diagSubjects,diagFreqs,ear,cfg.K);
            learnedBands=double(extractdata(encodeVMFBands(diagX,params.encoder)));
            similarity=compareSphericalSimilarity(D,diagMeta,learnedBands,ear);
            fprintf('  3B | %d pairs | Spearman %.3f | Pearson %.3f\n', ...
                similarity.nPairs,similarity.spearman,similarity.pearson);

            %% 3C | 2-D PCA visualization of trained band embeddings
            embedding2D=projectEmbeddings2D(learnedBands,diagMeta);
            fprintf('  3C | embedding PCA 2-D explained variance %.1f%%\n', ...
                embedding2D.explained2D);
            if cfg.plot3C && ear==cfg.ears(1) && fold==cfg.foldsToTrain(1)
                showEmbedding2D(embedding2D,ear,fold);
            end
        end

        % Separate sanity/normal models; never modify the PCA basis file.
        trained.params=exportParameters(params);
        trained.latentScale=latentScale;
        trained.pcaFile=pcaFile;
        trained.cfg=cfg;
        trained.runMode=cfg.runMode;
        trained.frequencyMode=cfg.frequencyMode;
        trained.sharedFrequencyIdx=sharedFreqIdx;
        if ~isempty(sharedFreqIdx)
            trained.sharedFrequencyHz=double(D.frequencies(sharedFreqIdx));
        else
            trained.sharedFrequencyHz=[];
        end
        if isSanity
            trained.lossMode='latent_mse'; % sanity deliberately fits stored PCA coefficients
        else
            trained.lossMode=cfg.lossMode;
        end
        if ~isSanity
            trained.linearMean=linearMean; % NMSE-optimal train-only weighted mean
            trained.trainStats=trainStats;
            trained.pcaProjectionStats=oracle;
        end
        trained.bestEpoch=bestEpoch;
        trained.bestScore=bestScore;
        trained.trainingHistory=history;
        trained.testStats=testStats;
        trained.post3A=post3A;
        trained.similarity3B=similarity;
        trained.embedding3C=embedding2D;
        trained.subjectIDs=double(D.subjectIDs(:));
        trained.trainIdx=tr; trained.valIdx=va; trained.testIdx=te;
        trained.trainUsedIdx=trainSubjects;
        if ~isSanity
            trained.trainLatentMSE=trainLatentMSE;
        end
        if isSanity
            trained.fixedTrainPicks=fixedTrainPicks;
            trained.sanityTrainLoss=trainLossFinal;
            trained.sanityTrainDb=trainRecon.rmseDb;
            trained.sanityOracleDb=trainPCA.rmseDb;
        end
        save(modelFile,'trained','-v7.3');
        fprintf('  Saved model: %s\n',modelFile);
        clear T params bestParams trained valTarget testTarget trainTarget trainAmplitude linearMean trainStats
    end
end
fprintf('\nDONE | mode=%s.\n',cfg.runMode);

%% LOCAL FUNCTIONS (keep these at the very end of the .m file)
function [X,meta] = collectBands(D,subjectIdx,freqIdx,ears,K)
    B = numel(subjectIdx)*numel(freqIdx)*numel(ears);
    X = zeros(5,K,B,'single');
    meta.subjectID = zeros(1,B);
    meta.subjectIdx = zeros(1,B);
    meta.ear = zeros(1,B);
    meta.freqIdx = zeros(1,B);
    meta.freqHz = zeros(1,B);
    meta.logScale = zeros(1,B,'single');
    b = 0;
    for s = subjectIdx(:).'
        for e = ears(:).'
            for f = freqIdx(:).'
                b = b + 1;
                m = D.allModels{s,f,e};
                assert(~isempty(m), 'Empty vMF fit: s=%d, f=%d, e=%d.',s,f,e);
                assert(isfield(m,'pi') && isfield(m,'mu') && ...
                       isfield(m,'kappa') && isfield(m,'scale'), ...
                       'Missing vMF fields: s=%d, f=%d, e=%d.',s,f,e);

                pi = double(m.pi(:));
                mu = double(m.mu);
                kappa = double(m.kappa(:));
                scale = double(m.scale);
                assert(numel(pi)==K && isequal(size(mu),[K,3]) && ...
                       numel(kappa)==K, 'Expected fixed K=%d fit.',K);
                assert(all(isfinite([pi;kappa;mu(:);scale])) && ...
                       all(pi>=0) && all(kappa>=0) && scale>=0, ...
                       'Invalid vMF parameters at s=%d, f=%d, e=%d.',s,f,e);
                assert(max(abs(vecnorm(mu,2,2)-1))<1e-2, ...
                       'vMF mean directions are not unit vectors.');
                assert(abs(sum(pi)-1)<1e-2, ...
                       'vMF mixture weights do not sum to one.');

                % Do NOT sort components. Component order must not matter.
                X(:,:,b) = single([pi.';mu.';log1p(kappa).']);
                meta.subjectID(b) = D.subjectIDs(s);
                meta.subjectIdx(b) = s;
                meta.ear(b) = e;
                meta.freqIdx(b) = f;
                meta.freqHz(b) = D.frequencies(f);
                meta.logScale(b) = single(log1p(scale));
            end
        end
    end
end

function p = initMLP(nIn,nHidden,nOut)
    % Plain dlarrays retain automatic differentiation for future training.
    p.W1 = dlarray(single(randn(nHidden,nIn)*sqrt(2/nIn)));
    p.b1 = dlarray(zeros(nHidden,1,'single'));
    p.W2 = dlarray(single(randn(nOut,nHidden)*sqrt(1/nHidden)));
    p.b2 = dlarray(zeros(nOut,1,'single'));
end

function Y = mlpForward(X,p)
    Y = p.W2 * relu(p.W1 * X + p.b1) + p.b2;
end

function [bandZ,componentZ] = encodeVMFBands(X,p)
    % X: numeric single [5,K,B]; outputs are differentiable dlarrays.
    % No extractdata/gather occurs inside this function.
    [nFeatures,K,B] = size(X);
    assert(nFeatures==5,'Expected five vMF component features.');

    pairIn = zeros(11,K,K,B,'single');
    for b = 1:B
        mu = X(2:4,:,b);
        g = mu.'*mu;            % Exact geometry, K x K
        vk = repmat(reshape(X(:,:,b),[5,K,1]),[1,1,K]);
        vj = repmat(reshape(X(:,:,b),[5,1,K]),[1,K,1]);
        pairIn(:,:,:,b) = cat(1,vk,vj,reshape(g,[1,K,K]));
    end

    psiOut = mlpForward(dlarray(reshape(pairIn,11,[])),p.psi);
    dPsi = size(psiOut,1);
    psiOut = reshape(psiOut,[dPsi,K,K,B]);
    interactions = sum(psiOut,3);  % sum over neighbors j, not over k
    phiIn = [dlarray(reshape(X,5,[]));reshape(interactions,dPsi,[])];

    phiOut = mlpForward(phiIn,p.phi);
    dEmbed = size(phiOut,1);
    componentZ = reshape(phiOut,[dEmbed,K,B]);
    bandZ = reshape(mean(componentZ,2),[dEmbed,B]);  % invariant pooling
end

function idx = drawFixedSharedFrequencySet(nFreq,M,seed)
    % Random subset of POSITIVE vMF bins; common to all subjects/epochs.
    % Restore the RNG so this choice does not affect network initialization.
    oldState=rng;
    rng(seed,'twister');
    idx=sort(randperm(nFreq,M)).';
    rng(oldState);
    assert(numel(idx)==M && numel(unique(idx))==M);
end

function picks = drawFrequencyPicks(nFreq,M,nSubjects,nRepeats)
    picks = zeros(M,nSubjects,nRepeats);
    for rep=1:nRepeats
        for s=1:nSubjects
            picks(:,s,rep) = randperm(nFreq,M).';
        end
    end
end

function [X,aux] = collectSparseBatch(D,subjects,ear,freqPick,K)
    % Column order: subject 1 frequencies 1..M, subject 2 1..M, etc.
    % aux rows: f/Nyquist, log(1+f)/log(1+Nyquist), log(1+scale).
    M = size(freqPick,1);
    nBatch = numel(subjects);
    assert(size(freqPick,2)==nBatch);
    X = zeros(5,K,M*nBatch,'single');
    aux = zeros(3,M*nBatch,'single');
    maxHz = double(max(D.frequencies(:)));
    for t=1:nBatch
        s=subjects(t);
        for i=1:M
            f=freqPick(i,t); b=(t-1)*M+i;
            m=D.allModels{s,f,ear};
            assert(~isempty(m),'Missing vMF s=%d f=%d ear=%d',s,f,ear);
            pi=single(m.pi(:)); mu=single(m.mu); ka=single(m.kappa(:));
            assert(numel(pi)==K && isequal(size(mu),[K,3]) && ...
                   numel(ka)==K && all(isfinite([double(pi);double(mu(:));double(ka)])) && ...
                   all(pi>=0) && all(ka>=0) && ...
                   isfinite(double(m.scale)) && double(m.scale)>=0, ...
                   'Invalid vMF dimensions/scale');
            X(:,:,b)=[pi.';mu.';log1p(ka).'];
            fHz=double(D.frequencies(f));
            aux(:,b)=single([fHz/maxHz; ...
                log1p(fHz)/log1p(maxHz);log1p(double(m.scale))]);
        end
    end
end

function zNorm = forwardSparse(X,aux,p,M)
    % Invariant to permutation of components within each band and to
    % permutation of observed frequency bands WITH their metadata.
    [bandZ,~] = encodeVMFBands(X,p.encoder);
    nBands = size(bandZ,2);
    assert(mod(nBands,M)==0 && isequal(size(aux),[3,nBands]));
    bandF = mlpForward([bandZ;dlarray(single(aux))],p.band);
    nSubjects=nBands/M;
    pooled = reshape(mean(reshape(bandF,[size(bandF,1),M,nSubjects]),2), ...
        [size(bandF,1),nSubjects]);
    zNorm = mlpForward(pooled,p.head);
end

function [loss,gradients] = modelGradients(p,X,aux,M,zTarget,ampTarget,mu,B,scale,lossMode)
    zNorm=forwardSparse(X,aux,p,M);
    diff=zNorm-dlarray(single(zTarget));
    if strcmp(lossMode,'latent_mse')
        loss=mean(diff.^2,'all');
    elseif strcmp(lossMode,'linear_nmse')
        % B is orthonormal, xhat=mu+B*zPred, zOracle=B'*(x-mu).
        % ||xhat-x||^2/||x||^2 = ||zPred-zOracle||^2/||x||^2
        %                          + ||x-PCAoracle(x)||^2/||x||^2.
        % The last term is CONSTANT w.r.t. encoder params. Thus this
        % weighted latent loss is an EXACT NMSE optimization objective
        % (up to the constant PCA floor), with much lower memory use.
        energy=single(sum(double(ampTarget).^2,1));
        assert(all(isfinite(energy) & energy>0),'Invalid subject energy.');
        diff=single(scale)*diff;
        loss=mean(sum(diff.^2,1)./dlarray(energy),'all');
    else
        error('Unknown lossMode: %s',lossMode);
    end
    gradients=dlgradient(loss,p);
end

function X = loadMagnitudeTargets(dataDir,subjectIDs,idx,ear,Nfft,L,Y64,dbFloor)
    nFreq=Nfft/2+1;
    X=zeros(size(Y64,1)*nFreq,numel(idx),'single');
    for k=1:numel(idx)
        id=double(subjectIDs(idx(k)));
        path=fullfile(dataDir,sprintf('pp%d_HRIRs_measured.sofa',id));
        if ~isfile(path)
            path=fullfile(dataDir,sprintf('pp%03d_HRIRs_measured.sofa',id));
        end
        assert(isfile(path),'Missing SOFA subject %d',id);
        sofa=SOFAload(path);
        pos=double(sofa.SourcePosition(:,1:2));
        Ymeasured=real_sh_matrix(L,deg2rad(pos(:,1)),deg2rad(pos(:,2)));
        h=squeeze(sofa.Data.IR(:,ear,:));
        H=fft(double(h),Nfft,2);
        C=Ymeasured\H(:,1:nFreq);
        assert(isequal(size(C),[size(Y64,2),nFreq]), ...
            'SOFA/SH target dimensions are inconsistent.');
        X(:,k)=single(reshape(max(abs(Y64*C),dbFloor),[],1));
    end
end

function ratios=subjectNmse(Aprediction,Atrue)
    assert(isequal(size(Aprediction),size(Atrue)));
    delta=double(Aprediction)-double(Atrue);
    energy=sum(double(Atrue).^2,1);
    assert(all(isfinite(energy) & energy>0),'Invalid true magnitude energy.');
    ratios=sum(delta.^2,1)./energy;
end

function S=pcaOracleStats(Xtarget,mu,B,linearMean,dbFloor)
    % LINEAR PCA projection, optimal for each subject under linear NMSE
    % among all predictions representable by mu+B*z (UNCLIPPED).
    if nargin<4 || isempty(linearMean), linearMean=mu; end
    if nargin<5 || isempty(dbFloor), dbFloor=1e-4; end
    z=B.'*(Xtarget-mu);
    proj=mu+B*z;
    truth=double(Xtarget);
    pred=double(proj);
    base=repmat(double(linearMean),1,size(Xtarget,2));
    S.nmse=mean(subjectNmse(pred,truth));
    S.baselineNmse=mean(subjectNmse(base,truth));
    S.globalNmse=sum((pred(:)-truth(:)).^2)/sum(truth(:).^2);
    S.negativeFraction=nnz(pred<0)/numel(pred);
    trueDb=20*log10(max(truth,dbFloor));
    projDb=20*log10(max(pred,dbFloor));
    baseDb=20*log10(max(base,dbFloor));
    S.rmseDb=sqrt(mean((trueDb(:)-projDb(:)).^2));
    S.baselineRmseDb=sqrt(mean((trueDb(:)-baseDb(:)).^2));
end

function S=evaluateSparseReconstruction(D,subjects,ear,picks,p,K,M,scale,mu,B,Xtrue,dbFloor)
    nRepeats=size(picks,3);
    assert(size(picks,2)==numel(subjects));
    nSubjects=numel(subjects);
    nPoints=numel(Xtrue)*nRepeats;
    totalSquaredDb=0;
    totalSquaredAmp=0;
    totalEnergyAmp=0;
    negativeCount=0;
    nmseEach=zeros(nSubjects,nRepeats);
    truth=double(Xtrue);
    truthDb=20*log10(max(truth,dbFloor));
    for rep=1:nRepeats
        [x,aux]=collectSparseBatch(D,subjects,ear,picks(:,:,rep),K);
        zNorm=single(extractdata(forwardSparse(x,aux,p,M)));
        xhat=double(mu+B*(scale*zNorm));
        diff=xhat-truth;
        totalSquaredAmp=totalSquaredAmp+sum(diff(:).^2);
        totalEnergyAmp=totalEnergyAmp+sum(truth(:).^2);
        nmseEach(:,rep)=subjectNmse(xhat,truth).';
        negativeCount=negativeCount+nnz(xhat<0);
        predDb=20*log10(max(xhat,dbFloor));
        deltaDb=predDb-truthDb;
        totalSquaredDb=totalSquaredDb+sum(deltaDb(:).^2);
    end
    S.nmse=mean(nmseEach(:));
    S.globalNmse=totalSquaredAmp/totalEnergyAmp;
    S.nmsePerSubject=mean(nmseEach,2);
    S.rmseDb=sqrt(totalSquaredDb/nPoints);
    S.negativeFraction=negativeCount/nPoints;
    S.nSubjects=nSubjects;
    S.nObservedBands=M;
    S.nRepeats=nRepeats;
end

function R = testLearnedPermutation(p,X,aux,M,nTrials,scale,B)
    [refBand,refComp]=encodeVMFBands(X,p.encoder);
    band0=double(extractdata(refBand));
    comp0=double(extractdata(refComp));
    ref=double(extractdata(forwardSparse(X,aux,p,M)));
    R.maxBandError=0;
    R.maxPredictionError=0;
    R.maxComponentEquivarianceError=0;
    R.maxReconstructionLinearError=0;
    K=size(X,2);
    for it=1:nTrials
        xp=X;
        permutations=zeros(K,M);
        for m=1:M
            permutations(:,m)=randperm(K).';
            xp(:,:,m)=X(:,permutations(:,m),m);
        end
        reord=randperm(M);
        xp=xp(:,:,reord);
        auxP=aux(:,reord);
        [newBand,newComp]=encodeVMFBands(xp,p.encoder);
        bandP=double(extractdata(newBand));
        compP=double(extractdata(newComp));
        for j=1:M
            expected=comp0(:,permutations(:,reord(j)),reord(j));
            actual=compP(:,:,j);
            R.maxComponentEquivarianceError=max( ...
                R.maxComponentEquivarianceError,max(abs(actual(:)-expected(:))));
        end
        pr=double(extractdata(forwardSparse(xp,auxP,p,M)));
        R.maxBandError=max(R.maxBandError, ...
            max(abs(bandP(:)-reshape(band0(:,reord),[],1))));
        R.maxPredictionError=max(R.maxPredictionError,max(abs(pr(:)-ref(:))));
        delta=single(B)*(single(scale)*single(pr-ref));
        R.maxReconstructionLinearError=max(R.maxReconstructionLinearError, ...
            max(abs(double(delta(:)))));
    end
end

function S = compareSphericalSimilarity(D,meta,embedding,ear)
    n=size(embedding,2);
    nPairs=n*(n-1)/2;
    dAnal=zeros(nPairs,1); dLearn=zeros(nPairs,1);
    self=zeros(n,1);
    models=cell(n,1);
    for a=1:n
        models{a}=D.allModels{meta.subjectIdx(a),meta.freqIdx(a),ear};
        self(a)=vmfOverlap(models{a},models{a});
    end
    k=0;
    for a=1:n
        for b=a+1:n
            k=k+1;
            Iab=vmfOverlap(models{a},models{b});
            cosS=Iab/sqrt(self(a)*self(b));
            cosS=min(1,max(0,cosS));
            dAnal(k)=sqrt(max(0,2-2*cosS));
            dLearn(k)=norm(embedding(:,a)-embedding(:,b));
        end
    end
    assert(all(isfinite(dAnal)) && all(isfinite(dLearn)), ...
        'Nonfinite spherical/embedding distances.');
    P=corrcoef(dAnal,dLearn);
    Q=corrcoef(rankValues(dAnal),rankValues(dLearn));
    S.nPairs=nPairs;
    S.pearson=P(1,2);
    S.spearman=Q(1,2);
    S.analyticMetric='Exact L2 cosine distance of unit-normalized spherical vMF mixture densities';
    S.embeddingMetric='Euclidean distance of learned band embeddings';
    S.analyticDistances=dAnal;
    S.embeddingDistances=dLearn;
end

function I = vmfOverlap(a,b)
    % Analytic integral of mixtures over the UNIT SPHERE:
    % f(x)=sum pi_i exp(kappa_i*mu_i'*x) / Z(kappa_i),
    % Z(kappa)=4*pi*sinh(kappa)/kappa.
    % Integral f_a*f_b = sum_ij pi_ai*pi_bj * Z(|ka*ua+kb*ub|)
    %                                      / (Z(ka)*Z(kb)).
    ka=double(a.kappa(:)); kb=double(b.kappa(:));
    ua=double(a.mu); ub=double(b.mu);
    va=ka.*ua; vb=kb.*ub;
    t=sqrt(sum((reshape(va,[numel(ka),1,3])+ ...
                reshape(vb,[1,numel(kb),3])).^2,3));
    z=logSphereZ(t)-logSphereZ(ka)-logSphereZ(kb).';
    weights=double(a.pi(:))*double(b.pi(:)).';
    I=sum(weights.*exp(z),'all');
end

function v=logSphereZ(t)
    % Stable log Z(kappa) with kappa=0 and with large concentrations.
    t=double(t);
    v=zeros(size(t));
    small=t<1e-3;
    mid=t>=1e-3 & t<20;
    big=t>=20;
    x=t(small);
    v(small)=log(4*pi)+log1p(x.^2/6+x.^4/120);
    x=t(mid);
    v(mid)=log(4*pi)+log(sinh(x)./x);
    x=t(big);
    v(big)=log(2*pi)+x-log(x)+log1p(-exp(-2*x));
end

function r=rankValues(x)
    % Statistics Toolbox-free average rank for ties.
    [sorted,idx]=sort(x(:));
    r=zeros(numel(x),1);
    k=1;
    while k<=numel(sorted)
        j=k;
        while j<numel(sorted) && sorted(j+1)==sorted(k)
            j=j+1;
        end
        r(idx(k:j))=(k+j)/2;
        k=j+1;
    end
end

function V=projectEmbeddings2D(embedding,meta)
    x=embedding.';
    xc=x-mean(x,1);
    [~,S,R]=svd(xc,'econ');
    s=diag(S);
    V.scores=xc*R(:,1:2);
    V.explained2D=100*sum(s(1:2).^2)/sum(s.^2);
    V.subjectID=meta.subjectID(:);
    V.freqHz=meta.freqHz(:);
end

function showEmbedding2D(V,ear,fold)
    figure('Name',sprintf('3C trained embeddings | ear %d fold %d',ear,fold));
    hold on;
    ids=unique(V.subjectID(:));
    colors=lines(numel(ids));
    f=double(V.freqHz(:));
    sizes=25+45*(f-min(f))/max(max(f)-min(f),eps);
    for j=1:numel(ids)
        t=V.subjectID==ids(j);
        scatter(V.scores(t,1),V.scores(t,2),sizes(t), ...
            'filled','MarkerFaceColor',colors(j,:), ...
            'DisplayName',sprintf('Subject %g',ids(j)));
    end
    hold off; grid on;
    xlabel('Learned embedding PC1'); ylabel('Learned embedding PC2');
    title(sprintf('3C | ear %d fold %d (marker size = frequency)',ear,fold));
    legend('Location','best');
end

function out=exportParameters(p)
    out=struct();
    names=fieldnames(p);
    for i=1:numel(names)
        name=names{i};
        if isstruct(p.(name))
            out.(name)=exportParameters(p.(name));
        else
            out.(name)=single(extractdata(p.(name)));
        end
    end
end
