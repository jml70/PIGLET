function cospectrum = nearcospectrum(cospectrum, basis, n_iter, R00)
    % G_hat = nearcospectrum(G, U, n_iter, variance)
    %
    % find a set matrices
    %   G_hat(:,:,i,j) = U(:,:,i,j) * H_ij * U(:,:,i,j)'
    % where each H_ij is positive semi-definite
    % which is nearest in the frobenius norm sense to the input G
    %
    % i.e. minimise
    %              M   N
    %   epsilon = sum sum ||G_hat(:,:,i,j) - G(:,:,i,j)||_F
    %             i=1 j=1
    % subject to the condition that G_hat is positive semi definite and
    % lies within the space spanned by U
    %
    % additionally, if the covariance R00 is specified
    % constrain the diagonal of the covariance matrix
    %   
    %        1   M   N
    %   R = --- sum sum G_hat(:,:,i,j)
    %       M*N i=1 j=1
    % to match
    %   diag(R) = diag(R00)
    arguments
        cospectrum  (:,:,:,:) 
        basis       (:,:,:,:)
        n_iter      (1,1) = 100
        R00         (:,:) = []
    end
    n_x2        = size(cospectrum, 3);
    n_x3        = size(cospectrum, 4);
    n_modes     = size(cospectrum, 1);
    n_basis     = size(basis, 2);
    assert(size(cospectrum,2) == n_modes, 'expected cospectrum to be P x P x M x N array');
    assert(size(basis,3) == n_x2 || size(basis,3)==1, 'expected size of basis to match cospectrum');
    assert(size(basis,4) == n_x3 || size(basis,4)==1, 'expected size of basis to match cospectrum');
    assert(size(basis,1) == n_modes, 'expected size of basis to match cospectrum');
    assert(mod(n_x2,2) == 1, 'expected size(cospectrum,3) to be odd');
    assert(mod(n_x3,2) == 1, 'expected size(cospectrum,3) to be odd');

    %% identify complex conjugate pairs of wavenumbers
    % coefficients appear in complex conjugate pairs
    %   alpha(:,:,k2pos,k3pos) = conj(alpha(:,:,k3neg,k2neg))
    n_k2        = (n_x2+1)/2;
    n_k3        = n_x3;
    k2pos       = 1 : (n_x2+1)/2;
    k3pos       = 1 : n_x3;
    k2neg       = [1 n_x2:-1:2];
    k2neg       = k2neg(1,k2pos);
    k3neg       = [1 n_x3:-1:2];

    %% project onto reduced basis
    Htilde      = pagemtimes(cospectrum , basis);
    Htilde      = pagemtimes(basis, 'ctranspose', Htilde , 'none');
    cospectrum  = pagemtimes(basis, Htilde);
    cospectrum  = pagemtimes(cospectrum, 'none', basis, 'ctranspose');

    %% specify covariance matrix constraint
    if isempty(R00)
        % conserve the variance
        R00         = real(mean(cospectrum, [3 4]));
        R00_target  = diag(R00);
        if any(R00_target<0)
            error('expected target variance to be positive');
        end
    elseif isvector(R00)
        % sanity check variance
        R00_target  = R00(:);
        assert(all(R00_target>=0), 'expected target variance to be positive')
    else
        % sanity check covariance
        R00_target  = 1/2*(R00+R00');
        lambda      = real(eig(R00_target));
        if any(lambda < 0)
            warning('expected covariance matrix to be positive definite, smallest eigenvalue is %g', min(lambda));
        end
    end

    %% truncate conjugate pairs
    if size(basis,3) > 1 || size(basis,4) > 1
        basis       = basis(:,:,k2pos,k3pos);
    end
    cospectrum  = cospectrum(:,:,k2pos,k3pos);
  
    %% find nearest positive-definite solution using alternating projections
    % solution satisfies the boundary conditions and continuity
    % solution is nearest to uiuj_covariance in the least-squares
    % sense, weighted by factor of rho(y,z)
    t_pocs=tic;
    for pocsit = 1 : n_iter
        %% fix the diagonal entry at x2=0 in the inverse transform
        % this does inverse transform at x1=x1',x2=0,x3=0
        % assuming conjugate symmetry
        Rij0            = real(mean(cospectrum(:,:,[k2pos,k2pos(1,2:end)],:), [3 4]));
        % residual required to correct variance at x1=x1', x2=0,x3=0
        if isvector(R00_target)
            Delta       = diag(R00_target - diag(Rij0));
        else
            Delta       = R00_target - Rij0;
        end
        % adds Delta function at x=0
        cospectrum      = cospectrum + Delta;
      
        %% project onto reduced basis
        Htilde          = pagemtimes(cospectrum , basis);
        Htilde          = pagemtimes(basis, 'ctranspose', Htilde , 'none');
        
        %% enforce positive definite condition in reduced basis
        % ensure eigenvalues are positive
        minL            = zeros(n_k2,n_k3);
        maxL            = zeros(n_k2,n_k3);
        traceBefore     = zeros(n_k2,n_k3);
        traceAfter      = zeros(n_k2,n_k3);
        nnz_eigs        = zeros(n_k2,n_k3);
        parfor ik2 = 1 : n_k2
            for ik3 = 1 : n_k3
                % sparse matrix multiply from spline coefficients to regular grid
                % find eigendecomposition
                H               = Htilde(:,:,ik2,ik3);
                H               = 1/2*(H+H');% ensure Hermitian property exactly; this accelerates call to eig
                [Phi,lambda]    = eig(H);
                lambda          = real(diag(lambda));
                % examine some statistics of eigenvalues
                minL(ik2,ik3)   = min(lambda);      % minimum eig
                maxL(ik2,ik3)   = max(lambda);      % maximum eig
                traceBefore(ik2,ik3)=sum(lambda);   % energy of wavenumber before nonneg
                nnz_eigs(ik2,ik3)= nnz(lambda>=0);  % number of positive eigs
                % enforce nonnegative constraint
                lambda          = max(lambda, 0);   % minimium eigenvalue is zero
                traceAfter(ik2,ik3)=sum(lambda);
                Hnonneg         = Phi * diag(lambda) * Phi'; % positive definite cospectrum
                Htilde(:,:,ik2,ik3) = Hnonneg;
            end
        end
        % find change in cospectrum from positive definite
        % accumulate least/greatest eigenvalues
        nnz_expected= numel(nnz_eigs) * size(Htilde,1);
        minL = min(minL(:));
        maxL = max(maxL(:));
        nnz_eigs = sum(nnz_eigs(:));
        % percentage increase in energy added to signal
        DeltaE = (sum(traceAfter,'all') / sum(traceBefore,'all') - 1)*100;
        fprintf('[it %3d, %10.1fs]: min(eigY) = %10.3g, max(eigY) = %10.3g, DeltaE = %+6.1f%%, %5d/%5d eigenvalues >= 0\n', ...
            pocsit, toc(t_pocs), minL, maxL, DeltaE, nnz_eigs, nnz_expected);

        %% project back up to cospectrum
        cospectrum = pagemtimes(basis, Htilde);
        cospectrum = pagemtimes(cospectrum, 'none', basis, 'ctranspose');
        
        %% termination: check if minimum eig above tolerance
        if minL > -eps(3*n_modes*n_x2*n_x3*maxL)
            fprintf('solution is positive definite. ')
            break;
        end
    end

    %% fill out missing complex conjugate pair
    cospectrum(:,:,k2neg,k3neg) = conj(cospectrum);
end