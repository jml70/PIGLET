function S = skimat(Phi1, Phi2)
    % skimat(Phi1, Phi2)
    % 
    % Structured Kernel Interpolation matrix operator
    %
    % For the stationary Gaussian process u(x) with covariance function 
    %   R(x,x') = R(x-x',0)
    % we approximate the covariance between points u(x_p) and u(x_q) 
    % using the structured kernel interpolation (SKI) method given
    % interpolation matrices Phi_1 and Phi_2.
    %
    % let 
    %   U = [u(x1); u(x2); ...; u(xN)] 
    % be the values of the process on a uniform grid x
    % and 
    %   Up = Phi_1 * U
    %   Uq = Phi_2 * U
    % be the interpolated values at points x_p and x_q
    % then the covariance between Up and Uq is approximated as
    %   R(x_p,x_q) = Phi_1 * R * Phi_2'
    % where 
    %   R = <U U'> 
    % is the covariance matrix on the uniform grid
    % this can be obtained from the autocorrelation sequence 
    %   r = [R(0), R(dx), R(2dx), ..., R((N-1)dx)]
    % as the circulant matrix 
    %   R = toeplitz(r, r([1 end:-1:2]))
    %
    % The matrices Phi1 and Phi2 may be sparse
    % 
    % Input:
    %  Phi1    (P,N)   interpolation matrix for points x_p
    %  Phi2    (1,N)   interpolation matrix for point x_q
    % Output:
    %  S       (P,N)   Structured Kernel Interpolation matrix
    %                  S * r = Phi1 * R * Phi2'
    arguments
        Phi1    (:,:)   double
        Phi2    (1,:)   double
    end

    %% check size of inputs
    P = size(Phi1,1);
    N = size(Phi1,2);
    assert(size(Phi2,2)==N, 'Phi2 should be size (1,%d)', N);

    %% create circulant matrix operator
    Phi2circ = toeplitz(Phi2, Phi2([1 N:-1:2]));
    S        = Phi1 * Phi2circ;