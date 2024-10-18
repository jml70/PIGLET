function [R,lambda] = nearcovar(R, n_iter)
    % find nearest covariance matrix to R, assuming that the diagonal
    % entries of R do not change
    arguments
        R       (:,:)
        n_iter  (1,1) = 100
    end
    N = size(R,1);
    assert(size(R,2) == N, 'expected R to be square');
    v = diag(R);
    
    assert(all(v>=0), 'expected non-negative entries on diagonal of R');

    %% initial eigendecomposition
    R = 1/2*(R+R');
    [Phi,lambda] = eig(R);
    lambda = diag(real(lambda));

    %% iterate
    for it = 1 : n_iter
        %% project onto nearest positive definite matrix
        R = Phi * diag(max(0, lambda)) * Phi';
        R = 1/2*(R+R');
        %% set diagonal
        R = R - diag(diag(R) - v);
        %% check for positive definite condition
        [Phi,lambda] = eig(R);
        lambda = diag(real(lambda));
        if min(lambda) > 0
            break;
        end
    end
    if min(lambda) < 0
        warning('solution did not converge');
    end
end

function [R,lambda] = PSD(R)
    R = 1/2*(R+R');
    [Phi,lambda] = eig(R);
    lambda = diag(real(lambda));
    R = Phi * diag(max(0, lambda)) * Phi';
    R = 1/2*(R+R');
end