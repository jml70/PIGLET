function C = dftmtx2(P, Q)
    % [C, j] = idftmtx2(P, Q)
    % 
    % return the convolution matrix C such that
    %
    %   F   = reshape(C*f(:), P, Q)
    %       = fft(fft(f, [], 2), [], 1)
    %
    % where it is assumed that f is a real valued signal
    arguments
        P {mustBeInteger,mustBePositive}
        Q {mustBeInteger,mustBePositive}
    end
    %assert(mod(P,2) == 1, 'expected P to be odd')
    %assert(mod(Q,2) == 1, 'expected Q to be odd')
    
    %% evaluate inverse discrete Fourier transform matrix
    % inverse transform defined for each dimension
    C1          = dftmtx(P);
    C2          = dftmtx(Q);
    % the kronecker product below evaluates DFT over x1 direction and x2
    % direction for flattened vector G(:)
    C1          = kron(eye(Q), C1);
    C2          = kron(C2, eye(P));
    % order does not matter in performing inverse transform
    C           = C2*C1; % = C1*C2
        
