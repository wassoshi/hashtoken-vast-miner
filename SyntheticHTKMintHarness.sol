// SPDX-License-Identifier: MIT
pragma solidity ^0.8.30;

/// @notice Local-only EVM harness for the HTK proof and mint(bytes32) ABI path.
/// It is never deployed to Ethereum and has no token or wallet logic.
contract SyntheticHTKMintHarness {
    bytes32 public prev_hash;
    uint256 public max_value;
    bytes32 public last_value;
    address public last_minter;
    uint256 public mint_count;

    constructor(bytes32 p, uint256 m) {
        prev_hash = p;
        max_value = m;
    }

    function mint(bytes32 value) external {
        require(
            uint256(keccak256(abi.encodePacked(value, prev_hash))) <= max_value,
            "invalid proof"
        );
        last_value = value;
        last_minter = msg.sender;
        unchecked {
            ++mint_count;
        }
    }
}
